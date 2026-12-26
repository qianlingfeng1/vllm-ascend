# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-decode SWA query rotation and simultaneous C8/ring publication."""

from functools import lru_cache

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import _decode_e4m3fn


@lru_cache(maxsize=8)
def make_scale_table(device: torch.device) -> torch.Tensor:
    """Cover every nonnegative BF16 bit pattern using the active backend.

    This is a device- and operator-dependent FP32 scale for one 128-value
    block. No model weights, positions, prompts or sampled values are used.
    """
    assert not torch.npu.is_current_stream_capturing()
    magnitudes = torch.arange(32768, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    blocks = magnitudes[:, None].expand(-1, 128).reshape(-1, 1, 512).contiguous()
    _, scales = torch_npu.npu_dynamic_block_quant(
        blocks, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    assert scales.numel() == 32768 and scales.dtype == torch.float32
    return scales.reshape(-1).contiguous()


@triton.jit
def _prepare_window_qkv(
    q,
    pe,
    x,
    mpos,
    cos_sin,
    max_pos,
    lut,
    ring,
    slots,
    physical,
    packed,
    packed_pe,
    packed_scale,
    packed_int,
    page_table,
    history,
    destinations,
    n,
    imports,
    QS: tl.constexpr,
    XS: tl.constexpr,
    KS: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE0: tl.constexpr,
    STRIDE1: tl.constexpr,
    WINDOW: tl.constexpr,
    TILE: tl.constexpr,
    DO_IMPORT: tl.constexpr,
):
    # The complete imported interval precedes the new logical rows. An
    # extra ring page ensures no overlap, even for a partial leading page.
    pid = tl.program_id(0).to(tl.int64)
    if DO_IMPORT:
        if pid * TILE < imports:
            req = pid // (WINDOW // TILE)
            if tl.load(history + (req + 1) * WINDOW - 1) >= 0:
                ids = pid * TILE + tl.arange(0, TILE)
                raw = tl.load(history + ids)
                dest = tl.load(destinations + ids)
                ok = (raw >= 0) & (dest >= 0)
                if tl.sum(ok.to(tl.int32), 0) > 0:
                    logical = tl.maximum(raw.to(tl.int64), 0)
                    block = tl.load(page_table + req * STRIDE0 + (logical // PAGE) * STRIDE1, ok, 0)
                    read = tl.where(ok, block.to(tl.int64) * PAGE + logical % PAGE, 0)
                    write = tl.maximum(dest.to(tl.int64), 0)
                    col = tl.arange(0, 512)
                    group_id = tl.arange(0, 4)
                    raw_bits = tl.load(packed + read[:, None] * ROW_BYTES + col[None, :])
                    scales = tl.load(packed_scale + read[:, None] * (ROW_BYTES // 4) + 160 + group_id[None, :])
                    fp = _decode_e4m3fn(raw_bits).reshape((TILE, 4, 128))
                    old = (fp * scales[:, :, None]).reshape((TILE, 512))
                    tl.store(ring + write[:, None] * 576 + col[None, :], old, ok[:, None])
                    pe_col = tl.arange(0, 64)
                    rope_bits = tl.load(packed_pe + read[:, None] * (ROW_BYTES // 2) + 256 + pe_col[None, :])
                    # Original C8 history import converts BF16 to FP32 before
                    # writing BF16. The A5 conversion canonicalizes every NaN
                    # (including signed and signaling NaNs) to 0x7fff.
                    code = rope_bits.to(tl.uint16, bitcast=True).to(tl.int32)
                    code = tl.where((code & 32767) > 32640, 32767, code)
                    val = code.to(tl.uint16).to(tl.bfloat16, bitcast=True)
                    tl.store(ring + write[:, None] * 576 + 512 + pe_col[None, :], val, ok[:, None])

    # One tile per eight heads. Only the first tile rotates K and handles
    # both writes for the row. Q is a private, absorbed query allocation.
    row = pid // 8
    part = pid % 8
    if row < n:
        lane = tl.arange(0, 32)
        dim = tl.arange(0, 64)
        is_h = ((lane % 3) == 1) & (lane <= 3 * HEIGHT)
        is_w = ((lane % 3) == 2) & (lane <= 3 * WIDTH)
        pos = mpos + row * PS1
        pt = tl.load(pos).to(tl.int64)
        ph = tl.load(pos + PS0).to(tl.int64)
        pw = tl.load(pos + 2 * PS0).to(tl.int64)
        coord = tl.where(is_h, ph, tl.where(is_w, pw, pt))
        coord = tl.where(coord < 0, coord + max_pos, coord)
        coord = tl.minimum(tl.maximum(coord, 0), max_pos - 1)
        offset = coord * 64 + lane
        c = tl.load(cos_sin + offset)
        s = tl.load(cos_sin + offset + 32)
        h = part * 8 + tl.arange(0, 8)
        addr = q + row * QS + h[:, None] * 576 + dim[None, :]
        qi = tl.load(addr)
        q1, q2 = tl.split(tl.reshape(qi, (8, 32, 2)))
        rotated = tl.interleave(q1 * c - q2 * s, q2 * c + q1 * s)
        tl.store(addr, rotated)

        if part == 0:
            kin = tl.load(pe + row * KS + dim)
            k1, k2 = tl.split(tl.reshape(kin, (32, 2)))
            k = tl.interleave(k1 * c - k2 * s, k2 * c + k1 * s)
            cols = tl.arange(0, 512)
            values = tl.load(x + row * XS + cols)
            mag = values.to(tl.uint16, bitcast=True).to(tl.int32) & 32767
            peak = tl.max(mag.reshape((4, 128)), axis=1)
            scale = tl.load(lut + peak)
            z = values.to(tl.float32).reshape((4, 128)) / scale[:, None]
            enc = tl.cast(z, tl.float8e4nv, fp_downcast_rounding="rtne")
            binary = enc.to(tl.uint8, bitcast=True)
            binary = tl.where(peak[:, None] > 32640, tl.full((4, 128), 0, tl.uint8), binary)
            dst = tl.load(slots + row).to(tl.int64)
            if dst >= 0:
                rec = binary.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale[:, None]
                bf = tl.cast(rec.reshape((512,)), tl.bfloat16, fp_downcast_rounding="rtne")
                tl.store(ring + dst * 576 + cols, bf)
                tl.store(ring + dst * 576 + 512 + dim, k)
            phys = tl.load(physical + row).to(tl.int64)
            if phys >= 0:
                tl.store(packed + phys * ROW_BYTES + cols, binary.reshape((512,)))
                tl.store(packed_pe + phys * (ROW_BYTES // 2) + 256 + dim, k)
                group = tl.arange(0, 4)
                tl.store(packed_scale + phys * (ROW_BYTES // 4) + 160 + group, scale)
                if ROW_BYTES > 656:
                    tail = 164 + tl.arange(0, 128)
                    tl.store(packed_int + phys * (ROW_BYTES // 4) + tail, 0, tail < ROW_BYTES // 4)


def prepare_window_qkv_(
    rope,
    mpos,
    q,
    pe,
    x,
    lut,
    ring,
    slots,
    physical,
    cache,
    *,
    table=None,
    history=None,
    destinations=None,
    page=128,
) -> bool:
    """Rotate the private query tail and populate SWA caches for a full graph.

    q is an in-place view of the last 64 channels of the absorbed Q.
    The caller owns this allocation exclusively. pe and x are read-only
    strided views into the prolog's KV result. Negatives suppress each
    store independently. History must precede this query group, with
    distinct destinations and a reserved extra page in the BF16 ring.
    All guards run before the first write. False requests the normal path.
    """
    if not HAS_TRITON or q.ndim != 3 or q.device.type != "npu":
        return False
    if not getattr(rope, "mrope_interleaved", False):
        return False
    sections = getattr(rope, "mrope_section", None)
    if not sections or len(sections) != 3 or min(sections) < 0 or sum(sections) != 32:
        return False
    # Each program imports eight historical KVs and rotates eight Q heads.
    tile = 8
    n = q.shape[0]
    if not (
        all(v.device == q.device for v in (pe, x, lut, ring, slots, physical, cache, mpos))
        and 0 < n <= 96
        and q.shape == (n, 64, 64)
        and q.stride() == (64 * 576, 576, 1)
        and q.dtype == pe.dtype == x.dtype == ring.dtype == torch.bfloat16
        and x.shape == (n, 512)
        and x.stride(-1) == 1
        and x.stride(0) >= 512
        and pe.shape == (n, 64)
        and pe.stride(-1) == 1
        and pe.stride(0) >= 64
        and mpos.shape == (3, n)
        and mpos.dtype in (torch.int64, torch.int32)
        and lut.shape == (32768,)
        and lut.dtype == torch.float32
        and lut.is_contiguous()
        and ring.ndim == 2
        and ring.shape[1] == 576
        and ring.is_contiguous()
        and all(
            u.numel() == n and u.is_contiguous() and u.dtype in (torch.int32, torch.int64) for u in (slots, physical)
        )
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and 656 <= cache.shape[1] <= 1168
        and cache.shape[1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and not rope.is_neox_style
        and rope.head_size == rope.rotary_dim == 64
        and hasattr(rope, "_match_cos_sin_cache_dtype")
    ):
        return False
    # The packed row is 512 FP8 bytes, 64 BF16 channels, four
    # FP32 scales and at most 512 bytes of zero-filled index sidecars.
    factors = rope._match_cos_sin_cache_dtype(q)
    if not (
        factors.device == q.device
        and factors.dtype == q.dtype
        and factors.ndim == 2
        and factors.shape[0]
        and factors.shape[1] == 64
        and factors.is_contiguous()
    ):
        return False
    importing = history is not None
    if not importing and (table is not None or destinations is not None):
        return False
    if importing and not (
        page in (64, 128)
        and table is not None
        and destinations is not None
        and history.ndim == 2
        and history.shape == destinations.shape
        and history.numel() > 0
        and history.shape[1] % tile == 0
        and history.is_contiguous()
        and destinations.is_contiguous()
        and table.ndim == 2
        and table.shape[0] == history.shape[0]
        and table.shape[1] > 0
        and n % history.shape[0] == 0
        and all(v.dtype in (torch.int32, torch.int64) and v.device == q.device for v in (history, destinations, table))
    ):
        return False
    imports = history.numel() if importing else 0
    strides = table.stride() if importing else (0, 1)
    window = history.shape[1] if importing else 1
    _prepare_window_qkv[(max(n * 8, imports // tile),)](
        q,
        pe,
        x,
        mpos,
        factors,
        factors.shape[0],
        lut,
        ring,
        slots,
        physical,
        cache,
        cache.view(torch.bfloat16),
        cache.view(torch.float32),
        cache.view(torch.int32),
        table,
        history,
        destinations,
        n,
        imports,
        q.stride(0),
        x.stride(0),
        pe.stride(0),
        *mpos.stride(),
        *rope.mrope_section[1:],
        cache.shape[1],
        page,
        *strides,
        window,
        tile,
        importing,
        num_warps=1,
        enable_fp_fusion=False,
        enable_graph_optimize=False,
    )
    return True
