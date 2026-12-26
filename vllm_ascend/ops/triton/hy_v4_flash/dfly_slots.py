# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the exact QSFA index layout from strided DFly logical positions."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _dfly_qsfa_slots(
    history,
    tail,
    first,
    pages,
    out,
    hstride,
    tstride,
    qstride,
    pstride,
    bstride,
    ncols,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    HISTORY: tl.constexpr,
    TILE: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    # Map each tile once for all queries in the request. Only the first
    # tile owns the local, causal prefix of the output row.
    block_id = tl.program_id(0)
    b = block_id // (HISTORY // TILE)
    part = block_id % (HISTORY // TILE)
    x = part * TILE + tl.arange(0, TILE)
    pos = tl.load(history + b * hstride + x)
    # Replace invalid addresses before constructing pointers, even for masked lanes.
    live = (pos >= 0) & (pos < ncols * PAGE)
    p = tl.where(live, pos, 0).to(tl.int32)
    page_ids = tl.arange(0, BLOCKS)
    row = tl.load(pages + b * bstride + page_ids, page_ids < ncols, 0)
    block = tl.gather(row, p // PAGE, 0)
    physical = tl.where(live, block * PAGE + p % PAGE, -1)
    for k in tl.static_range(WIDTH):
        dst = out + (b * WIDTH + k) * (128 + HISTORY)
        tl.store(dst + 128 + x, physical)
    if part == 0:
        anchor = tl.load(first + b * pstride)
        lane = tl.arange(0, 128)
        for k in tl.static_range(WIDTH):
            y = tl.load(tail + b * tstride + k * qstride + lane, lane < WIDTH, -1)
            offset = tl.where(y >= 0, y - anchor, -1)
            tl.store(out + (b * WIDTH + k) * (128 + HISTORY) + lane, offset.to(tl.int32))


def fused_dfly_slots(
    history: torch.Tensor, tail: torch.Tensor, first: torch.Tensor, pages: torch.Tensor, page: int
) -> torch.Tensor | None:
    """Return None on unsupported layouts so the reference path remains available."""
    if not HAS_TRITON or history.device.type != "npu" or tail.ndim != 3:
        return None
    batch, width, local = tail.shape
    if not (
        0 < width == local <= 8
        and 0 < batch * width <= 768
        and history.shape == (batch, 2048)
        and first.shape == (batch, 1, 1)
        and pages.ndim == 2
        and pages.shape[0] == batch
        and page in (64, 128)
        and 0 < pages.shape[1] <= 16384
        and pages.dtype == torch.int32
        and all(
            t.device == history.device
            and t.dtype in (torch.int32, torch.int64)
            and t.stride(-1) == 1
            and t.stride(0) < (1 << 30) // batch
            for t in (history, tail, pages)
        )
        and first.stride(0) < (1 << 30) // batch
        and tail.stride(1) < (1 << 30) // width
        and first.device == history.device
        and first.dtype in (torch.int32, torch.int64)
    ):
        return None
    result = torch.empty(
        (batch, width, 1, 128 + history.shape[1]),
        device=history.device,
        dtype=torch.int32,
    )
    tile = 512
    _dfly_qsfa_slots[(batch * (2048 // tile),)](
        history,
        tail,
        first,
        pages,
        result,
        history.stride(0),
        tail.stride(0),
        tail.stride(1),
        first.stride(0),
        pages.stride(0),
        pages.shape[1],
        width,
        page,
        history.shape[1],
        tile,
        triton.next_power_of_2(pages.shape[1]),
        num_warps=1,
    )
    return result
