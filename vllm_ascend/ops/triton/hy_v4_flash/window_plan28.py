# SPDX-License-Identifier: Apache-2.0
"""Single-request Q6 window plan. No attention, cache payload, or metadata computation here."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _window_plan_28(
    lengths, requests, mapping, flags, cu, used, cache_lens, table, slots, history, destinations,
    ROWS: tl.constexpr,
):
    task = tl.program_id(0)
    coord = tl.arange(0, 16)
    row = tl.load(requests).to(tl.int64)
    end = tl.load(lengths).to(tl.int64) - 6
    mask = tl.load(mapping + coord, coord < 6, -1) >= 0
    live = (row >= 0) & mask & (coord < 6)
    count = tl.sum(live.to(tl.int32), 0)
    base = 1 + row * 6
    remainder = (end % 768).to(tl.int32)
    phase = tl.where(remainder < 0, remainder + 768, remainder)
    if task == 0:
        fresh = phase + coord
        fresh = tl.where(fresh >= 768, fresh - 768, fresh)
        tl.store(slots + coord, tl.where(live, base * 128 + fresh, -1), coord < 6)
        # The first live query can see 511 old tokens. The oldest page may be partial.
        start = tl.where(end < 511, 0, phase - 511)
        start = tl.where(start < 0, start + 768, start)
        col = (start >> 7) + coord
        col = tl.where(col >= 6, col - 6, col)
        first = (row >= 0) & (tl.load(mapping) >= 0)
        tl.store(table + coord, tl.where(first, base + col, 0).to(tl.int32), coord < 6)
        prefix = tl.where(end < 511, end, 511 + (start & 127))
        extent = tl.maximum((prefix + count).to(tl.int32), 0)
        tl.store(cu, 0)
        tl.store(cu + 1, 6)
        tl.store(used, count)
        tl.store(cache_lens, tl.where(count > 0, extent, 0))
    else:
        # These writers are disjoint. No consumer can run before all stores complete.
        offset = (task - 1) * ROWS + tl.arange(0, ROWS)
        valid = (tl.load(flags) != 0) & (count > 0)
        pos = end - 512 + offset
        ordinal = phase - 512 + offset
        ordinal = tl.where(ordinal < 0, ordinal + 768, ordinal)
        active = valid & (pos >= 0)
        tl.store(history + offset, tl.where(active, pos, -1))
        tl.store(destinations + offset, tl.where(active, base * 128 + ordinal, -1))


def _supported(lengths, requests, mapping, flags):
    if not HAS_TRITON or type(lengths) is not torch.Tensor or lengths.device.type != "npu":
        return False
    if type(requests) is not torch.Tensor or requests.shape != (1,):
        return False
    if lengths.shape != (1,) or lengths.dtype != torch.int32:
        return False
    inputs = ((mapping, 6), (requests, 1), (flags, 1))
    if not all(
        type(t) is torch.Tensor and t.device == lengths.device and t.ndim == 1
        and t.is_contiguous() and t.numel() >= size and t.dtype == torch.int32
        for t, size in inputs
    ):
        return False
    try:
        dev = lengths.device
        props = torch.npu.get_device_properties(dev)
        limit = torch.npu.get_stream_limit(torch.npu.current_stream(dev))
        return (
            dev.index == torch.npu.current_device()
            and (props.name, props.cube_core_num, props.vector_core_num) == ("Ascend950DT_9572", 28, 56)
            and limit["vector_core_num"] >= 56
        )
    except (TypeError, AttributeError, KeyError, RuntimeError, ValueError):
        return False


def make_q6_plan(lengths, requests, mapping, flags):
    rows = 128
    if not _supported(lengths, requests, mapping, flags):
        return None
    cu = lengths.new_empty(2, dtype=torch.int32)
    used = lengths.new_empty(1, dtype=torch.int32)
    cache_lens = lengths.new_empty(1, dtype=torch.int32)
    table = lengths.new_empty((1, 6), dtype=torch.int32)
    slots = lengths.new_empty(6, dtype=torch.int64)
    history = lengths.new_empty((1, 512), dtype=torch.int64)
    destinations = torch.empty_like(history)
    _window_plan_28[(1 + 512 // rows,)](
        lengths, requests, mapping, flags, cu, used, cache_lens, table, slots, history, destinations, rows,
        num_warps=1,
    )
    return cu, used, cache_lens, table, slots, history, destinations
