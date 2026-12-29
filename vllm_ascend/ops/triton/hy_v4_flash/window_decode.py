# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q6 SWA ring geometry. All request-dependent inputs are tensors read at replay."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _window_plan(
    lengths,
    owners,
    mappings,
    seed,
    cu,
    used,
    lens,
    table,
    slots,
    history,
    destinations,
    B: tl.constexpr,
    SEED: tl.constexpr,
):
    row = tl.program_id(0)
    # Sequence lengths are nonnegative. Compute the single page rotation once
    # per request. The six new rows and all 512 historical rows share it.
    end = tl.load(lengths + row).to(tl.int64) - 6
    owner = tl.load(owners + row).to(tl.int64)
    base = 1 + owner * 6
    origin = tl.maximum(end - 511, 0) // 128
    # C remainder on negative arguments differs from torch.remainder. Bias
    # only the short sequences, including padded requests of length zero.
    start = (tl.where(end < 0, end + 768, end) % 768).to(tl.int32)
    lane = tl.arange(0, 8)
    idx = row * 6 + lane
    live = (tl.load(mappings + idx, lane < 6, -1) >= 0) & (owner >= 0)
    count = tl.sum(live.to(tl.int32), 0)
    first = (tl.load(mappings + row * 6) >= 0) & (owner >= 0)
    col = start + lane
    col = tl.where(col >= 768, col - 768, col)
    tl.store(slots + idx, tl.where(live, base * 128 + col, -1), lane < 6)
    rot = (origin % 6).to(tl.int32) + lane
    rot = tl.where(rot >= 6, rot - 6, rot)
    tl.store(table + idx, tl.where(first, base + rot, 0).to(tl.int32), lane < 6)
    n = tl.maximum((end - origin * 128 + count).to(tl.int32), 0)
    tl.store(lens + row, tl.where(count == 0, 0, n))
    tl.store(used + row, count)
    tl.store(cu + row, row * 6)
    if row == 0:
        tl.store(cu + B, B * 6)
    if SEED:
        # Every row is overwritten even on a warm replay after cold admission.
        cold = (tl.load(seed + row) != 0) & (count != 0)
        i = tl.arange(0, 512)
        logical = end - 512 + i
        ok = cold & (logical >= 0)
        pos = start - 512 + i
        pos = tl.where(pos < 0, pos + 768, pos)
        tl.store(history + row * 512 + i, tl.where(ok, logical, -1))
        tl.store(destinations + row * 512 + i, tl.where(ok, base * 128 + pos, -1))


def build_window_plan(lengths, owners, mappings, seed=None):
    """Return WindowPlan positional arguments. Decline before any allocations."""
    b = lengths.shape[0]
    d = lengths.device
    if not HAS_TRITON or d.type != "npu" or b not in (4, 8, 16):
        return None
    if not all(
        x.ndim == 1 and x.device == d and x.is_contiguous() and x.numel() >= n and x.dtype in (torch.int32, torch.int64)
        for x, n in ((lengths, b), (owners, b), (mappings, 6 * b))
    ):
        return None
    if seed is not None and not (
        seed.ndim == 1
        and seed.numel() >= b
        and seed.device == d
        and seed.is_contiguous()
        and seed.dtype in (torch.int32, torch.int64)
    ):
        return None
    cu, used, lens, table = (torch.empty(s, dtype=torch.int32, device=d) for s in ((b + 1,), (b,), (b,), (b, 6)))
    slots = torch.empty((6 * b,), dtype=torch.int64, device=d)
    history = dest = None
    if seed is not None:
        history = torch.empty((b, 512), dtype=torch.int64, device=d)
        dest = torch.empty_like(history)
    _window_plan[(b,)](
        lengths, owners, mappings, seed, cu, used, lens, table, slots, history, dest, B=b, SEED=seed is not None
    )
    return cu, used, lens, table, slots, history, dest


@triton.jit
def _masked_gate(X, G, Slots, Out, TILE: tl.constexpr, PER_ROW: tl.constexpr):
    p = tl.program_id(0)
    i = p * TILE + tl.arange(0, TILE)
    valid = tl.load(Slots + p // PER_ROW) >= 0
    x = tl.load(X + i)
    g = tl.load(G + i)
    # Mask prior to multiplication, preserving signed zero and nonfinite semantics.
    z = tl.where(valid, x.to(tl.float32), 0.0) * g.to(tl.float32)
    tl.store(Out + i, z.to(tl.bfloat16))


def masked_gate(x: torch.Tensor, g: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Zero invalid rows before applying the original BF16 gate."""
    tile = 8192
    assert x.shape == g.shape and x.dtype == g.dtype == torch.bfloat16
    assert x.is_contiguous() and g.is_contiguous() and slots.is_contiguous()
    assert x.ndim == 2 and x.shape[1] % tile == 0 and slots.shape == (x.shape[0],)
    y = torch.empty_like(x)
    _masked_gate[(x.numel() // tile,)](x, g, slots, y, tile, x.shape[1] // tile)
    return y
