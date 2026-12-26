# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather paged field."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

_WORD_BYTES = torch.int32.itemsize

_PAGE_ROWS = 64
_CACHE_ROW_BYTES = 1000


@triton.jit(do_not_specialize=["count"])
def _gather_paged_field(
    cache,
    table,
    positions,
    out,
    count,
    per_batch,
    table_stride,
    table_column_stride: tl.constexpr,
    cache_row_stride: tl.constexpr,
    cache_column_stride: tl.constexpr,
    position_row_stride: tl.constexpr,
    position_column_stride: tl.constexpr,
    page_size: tl.constexpr,
    first: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    clamp_negative: tl.constexpr = False,
    flat_positions: tl.constexpr = True,
):
    i = tl.program_id(0) * rows + tl.arange(0, rows)
    j = tl.arange(0, cols)
    has_rows = True
    if positions is None:
        # The contiguous range path keeps its one page-table load per program.
        page = tl.load(table + tl.program_id(0)).to(tl.int64)
        slot = page * page_size + tl.arange(0, rows)
    else:
        request = i // per_batch
        if flat_positions:
            pos = tl.load(positions + i, mask=i < count, other=0)
        else:
            offset = i % per_batch
            pos = tl.load(
                positions + request * position_row_stride + offset * position_column_stride,
                mask=i < count,
                other=0,
            )
        if clamp_negative:
            has_rows = tl.max(tl.where(i < count, pos, -1), 0) >= 0
            pos = tl.maximum(pos, 0).to(tl.int64)
        page = tl.load(
            table + request * table_stride + (pos // page_size) * table_column_stride,
            mask=(i < count) & has_rows,
            other=0,
        )
        slot = page.to(tl.int64) * page_size + pos % page_size
    mask = (i[:, None] < count) & (j[None, :] < width)
    output = out + i[:, None] * width + j[None, :]
    if has_rows:
        values = tl.load(
            cache + slot[:, None] * cache_row_stride + (first + j[None, :]) * cache_column_stride,
            mask=mask,
            other=0,
        )
        tl.store(output, values, mask=mask)
    else:
        tl.store(output, 0, mask=mask)


def _gather_fields(
    cache,
    table,
    positions,
    output,
    page_size,
    first,
    tile_rows,
    *,
    clamp_negative=False,
    flat_positions=True,
    num_warps=4,
):
    selected = None if positions is None else positions.reshape(1 if table.ndim == 1 else positions.shape[0], -1)
    count = output.shape[0] if selected is None else selected.numel()
    if count:
        width = output.shape[-1]
        flat = flat_positions and (selected is None or selected.is_contiguous())
        _gather_paged_field[(triton.cdiv(count, tile_rows),)](
            cache,
            table,
            selected,
            output,
            count,
            1 if selected is None else selected.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            table.stride(-1),
            *cache.stride(),
            *((0, 1) if selected is None or flat else selected.stride()),
            page_size,
            first,
            width,
            tile_rows,
            triton.next_power_of_2(width),
            clamp_negative,
            flat,
            num_warps=num_warps,
        )


def gather_paged_field(cache, table, positions, page_size, start, end):
    width = (end - start) // _WORD_BYTES
    output = torch.empty((*positions.shape, width), dtype=torch.int32, device=cache.device)
    # This dense field entry is shared by target and draft. Launch directly
    # to retain the draft's eager dispatch cost; other layouts use _gather_fields.
    if positions.numel():
        _gather_paged_field[(triton.cdiv(positions.numel(), 16),)](
            cache.view(torch.int32),
            table,
            positions,
            output,
            positions.numel(),
            positions.numel() if table.ndim == 1 else positions.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            table.stride(-1),
            cache.shape[-1] // _WORD_BYTES,
            1,
            0,
            1,
            page_size,
            start // _WORD_BYTES,
            width,
            16,
            triton.next_power_of_2(width),
            num_warps=4,
        )
    return output.view(torch.uint8)


def supports_paged_cache_copy(cache, table, block_size, *, supported_block_sizes=(_PAGE_ROWS,)):
    """Validate dense HY4 rows; fixed-page gather callers retain 64-row pages."""
    return (
        HAS_TRITON
        and cache.device.type == "npu"
        and is_950()
        and cache.dtype == torch.uint8
        and cache.ndim == 2
        and cache.is_contiguous()
        and cache.size(-1) == _CACHE_ROW_BYTES
        and cache.storage_offset() % _WORD_BYTES == 0
        and block_size in supported_block_sizes
        and table.dtype in (torch.int32, torch.int64)
        and table.ndim == 1
        and table.is_contiguous()
        and table.device == cache.device
    )


def copy_paged_cache_lanes(cache, table, rows, first_byte, row_bytes):
    """Copy a contiguous logical range using the same field-gather operation."""
    output = torch.empty((rows, row_bytes), device=cache.device, dtype=torch.uint8)
    _gather_fields(
        cache.view(torch.int32),
        table,
        None,
        output.view(torch.int32),
        _PAGE_ROWS,
        first_byte // _WORD_BYTES,
        _PAGE_ROWS,
        num_warps=1,
    )
    return output


def gather_packed_c8_rows(cache, table, block_size, positions):
    """Copy valid C8 rows. Negative positions are padding and must be masked by the caller."""
    output = torch.empty((*positions.shape, C8_ROW_BYTES), device=cache.device, dtype=cache.dtype)
    _gather_fields(cache, table, positions, output, block_size, 0, 32, clamp_negative=True, flat_positions=False)
    return output


@triton.jit
def _tail_fields(
    cache,
    table,
    lengths,
    raw,
    coords,
    first,
    end,
    WORDS: tl.constexpr,
    OFFSET: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_S: tl.constexpr,
    LEN_S: tl.constexpr,
    QUERIES: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // WIDTH
    length = tl.load(lengths + req * LEN_S).to(tl.int64)
    a = tl.maximum(length - QUERIES, 0) // 4
    b = length // 4
    if (row % WIDTH) == 0:
        tl.store(first + req, a)
        tl.store(end + req, b)
    pos = a * 4 + row % WIDTH
    # As in the original gather, pad incomplete groups with physical row
    # table[req,0]*PAGE. The active interval remains [a,b).
    pos = tl.where(pos < 4 * b, pos, 0)
    page = tl.load(table + req * TABLE_S + pos // PAGE).to(tl.int64)
    src = cache + (page * PAGE + pos % PAGE) * WORDS + OFFSET
    lane = tl.arange(0, 64)
    field = tl.load(src + lane)
    tl.store(raw + row * 64 + lane, field)
    m = tl.arange(0, 8)
    loc = tl.load(src + 64 + m, m < 6, other=0)
    tl.store(coords + row * 6 + m, loc, m < 6)


def tail_fields(cache, table, page, lengths, num_queries, ratio, offset, end, position_ndim):
    """Read raw BF16 index features and packed INT64 coordinates for the decode tail."""
    if not (
        HAS_TRITON
        and is_950()
        and cache.device.type == "npu"
        and cache.device == table.device == lengths.device
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.storage_offset() % 4 == 0
        and cache.shape[1] % 4 == 0
        and cache.shape[0] >= page
        and cache.shape[0] % page == 0
        and page in (64, 128)
        and ratio == 4
        and 1 <= num_queries <= 6
        and 0 <= offset < end <= cache.shape[1]
        and end - offset == 280
        and offset % 4 == 0
        and table.ndim == 2
        and table.stride(1) == 1
        and table.stride(0) > 0
        and table.shape[1] > 0
        and table.dtype in (torch.int32, torch.int64)
        and lengths.ndim == 1
        and lengths.dtype in (torch.int32, torch.int64)
        and table.shape[0] == lengths.shape[0]
        and 0 < table.shape[0] <= 32
        and position_ndim in (1, 2)
    ):
        return None
    width = (num_queries + 3) // 4 * 4
    rows = table.shape[0] * width
    raw = cache.new_empty((rows, 64), dtype=torch.int32)
    coords = cache.new_empty((rows, 6), dtype=torch.int32)
    first = torch.empty_like(lengths, memory_format=torch.contiguous_format)
    stop = torch.empty_like(first)
    _tail_fields[(rows,)](
        cache.view(torch.int32),
        table,
        lengths,
        raw,
        coords,
        first,
        stop,
        cache.shape[1] // 4,
        offset // 4,
        page,
        table.stride(0),
        lengths.stride(0),
        num_queries,
        width,
        num_warps=1,
    )
    pos = coords.view(torch.int64)
    return raw.view(torch.bfloat16), pos[:, 0] if position_ndim == 1 else pos.T, first, stop
