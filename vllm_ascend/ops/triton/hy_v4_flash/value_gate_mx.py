# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""First round the absorbed V projection, then round the masked BF16 gate product.

The MX exponent belongs to groups of 32 channels. Each Triton program owns
complete groups for one head, preserving the linear layer's scale pair order.
"""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice


@triton.jit
def _project_value_gate_mx(
    X,
    W,
    Gate,
    Slots,
    Q,
    S,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    XT: tl.constexpr,
    XH: tl.constexpr,
    WH: tl.constexpr,
    MASKED: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TM: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tile // (256 // BN)
    col = tile % (256 // BN) * BN + tl.arange(0, BN)
    i = tl.arange(0, 16)
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for block in range(0, 512, BK):
        k = block + tl.arange(0, BK)
        a = tl.load(X + head * XH + i[:, None] * XT + k[None, :], i[:, None] < ROWS, 0.0)
        w = tl.load(W + head * WH + k[:, None] * 256 + col[None, :])
        acc = tl.dot(a, w, acc)
    if TM < 16:
        z = extract_slice(acc, offsets=(0, 0), sizes=(TM, BN), strides=(1, 1)).to(tl.bfloat16)
    else:
        z = acc.to(tl.bfloat16)
    row = tl.arange(0, TM)
    off = row[:, None] * (HEADS * 256) + head * 256 + col[None, :]
    valid = row < ROWS
    g = tl.load(Gate + off, valid[:, None], 0.0)
    v = z.to(tl.float32)
    if MASKED:
        active = tl.load(Slots + row, valid, -1) >= 0
        v = tl.where(active[:, None], v, 0.0)
    p = (v * g.to(tl.float32)).to(tl.bfloat16)
    v32 = tl.reshape(p, (TM * (BN // 32), 32))
    bits = v32.to(tl.int16, bitcast=True)
    peak = (tl.max(bits & 0x7F80, axis=1) >> 7).to(tl.int32)
    scale = tl.maximum(peak - 8, 0)
    inv = ((254 - scale) << 23).to(tl.float32, bitcast=True)
    scaled = v32.to(tl.float32) * inv[:, None]
    clipped = tl.minimum(tl.maximum(scaled, -448.0), 448.0)
    packed = tl.cast(clipped, tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.uint8, bitcast=True)
    signed_zero = ((bits >> 8) & 0x80).to(tl.uint8)
    result = tl.where(scale[:, None] == 0, signed_zero, packed)
    codes = tl.where(peak[:, None] == 255, 0, result).to(tl.uint8)
    tl.store(Q + off, tl.reshape(codes, (TM, BN)), valid[:, None])
    s = tl.reshape(tl.where(peak == 255, 255, scale).to(tl.uint8), (TM, BN // 32))
    offset = row[:, None] * (HEADS * 8) + tile * (BN // 32) + tl.arange(0, BN // 32)[None, :]
    tl.store(S + offset, s, valid[:, None])


def value_gate_mx(
    context: torch.Tensor,
    w: torch.Tensor,
    gate: torch.Tensor,
    slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return a prepared MX input or None for the caller's existing BF16 path."""
    if context.ndim != 3 or w.ndim != 3 or context.device.type != "npu" or extract_slice is None:
        return None
    rows, heads, width = context.shape
    if not (
        0 < rows <= 12
        and heads > 0
        and width == 512
        and w.shape == (heads, 512, 256)
        and gate.shape == (rows, heads * 256)
        and (context.is_contiguous() or context.transpose(0, 1).is_contiguous())
        and gate.is_contiguous()
        and w.is_contiguous()
        and w.dtype == context.dtype == gate.dtype == torch.bfloat16
        and w.device == context.device == gate.device
        and all(torch_npu.get_npu_format(x) in (0, 2) for x in (context, w, gate))
    ):
        return None
    if slots is not None and not (
        slots.is_contiguous()
        and slots.shape == (rows,)
        and slots.device == gate.device
        and slots.dtype in (torch.int32, torch.int64)
    ):
        return None
    codes = torch.empty_like(gate, dtype=torch.uint8)
    scales = torch.empty((rows, heads * 4, 2), device=gate.device, dtype=torch.uint8)
    _project_value_gate_mx[(heads,)](
        context,
        w,
        gate,
        slots if slots is not None else scales,
        codes,
        scales,
        rows,
        heads,
        context.stride(0),
        context.stride(1),
        w.stride(0),
        slots is not None,
        256,
        256,
        8 if rows <= 8 else 16,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return codes.view(torch.float8_e4m3fn), scales
