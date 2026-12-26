# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pack attention projections."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _split_rope_projection(
    projection, main, rotary, rows, program, MAIN: tl.constexpr, ROPE: tl.constexpr, BLOCK: tl.constexpr
):
    row = program * BLOCK + tl.arange(0, BLOCK)
    a = tl.arange(0, triton.next_power_of_2(MAIN))
    b = tl.arange(0, ROPE)
    base = row[:, None] * (MAIN + ROPE)
    first = tl.load(projection + base + a[None, :], (row[:, None] < rows) & (a[None, :] < MAIN), other=0)
    second = tl.load(projection + base + MAIN + b[None, :], row[:, None] < rows, other=0)
    tl.store(main + row[:, None] * MAIN + a[None, :], first, (row[:, None] < rows) & (a[None, :] < MAIN))
    tl.store(rotary + row[:, None] * ROPE + b[None, :], second, row[:, None] < rows)


@triton.jit(do_not_specialize=["rows", "q_programs"])
def _pack_attention_projections(
    q,
    kv,
    q_nope,
    q_pe,
    kv_latent,
    k_pe,
    rows,
    q_programs,
    HEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if program < q_programs:
        _split_rope_projection(q, q_nope, q_pe, rows * HEADS, program, NOPE, ROPE, Q_TILE)
    else:
        _split_rope_projection(kv, kv_latent, k_pe, rows, program - q_programs, LATENT, ROPE, KV_TILE)


def pack_attention_projections(query, kv, rope_dim):
    rows, heads, q_width = query.shape
    nope_dim = q_width - rope_dim
    latent_dim = kv.shape[-1] - rope_dim
    q_nope = query.new_empty((rows, heads, nope_dim))
    q_pe = query.new_empty((rows, heads * rope_dim))
    latent = kv.new_empty((rows, latent_dim))
    k_pe = kv.new_empty((rows, rope_dim))
    kv_tile = 8
    # Keep each Q tile at most as large as the 16-head path.
    q_tile = min(triton.next_power_of_2(heads), 16) * kv_tile
    q_programs = triton.cdiv(rows * heads, q_tile)
    _pack_attention_projections[(q_programs + triton.cdiv(rows, kv_tile),)](
        query,
        kv,
        q_nope,
        q_pe,
        latent,
        k_pe,
        rows,
        q_programs,
        heads,
        nope_dim,
        latent_dim,
        rope_dim,
        q_tile,
        kv_tile,
    )
    return q_nope, q_pe, latent, k_pe


@triton.jit
def _pack_decode_rotary_inputs(
    query,
    key,
    query_out,
    key_out,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_COL: tl.constexpr,
    K_ROW: tl.constexpr,
    K_COL: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    col = tl.arange(0, WIDTH)
    value = tl.load(
        query + row * Q_ROW + head[:, None] * Q_HEAD + col[None, :] * Q_COL,
        head[:, None] < HEADS,
        other=0,
    )
    tl.store(
        query_out + row * HEADS * WIDTH + head[:, None] * WIDTH + col[None, :],
        value,
        head[:, None] < HEADS,
    )
    if tl.program_id(1) == 0:
        key_value = tl.load(key + row * K_ROW + col * K_COL)
        tl.store(key_out + row * WIDTH + col, key_value)


def pack_decode_rotary_inputs(query, key):
    """Pack the two BF16 rotary views without changing either projection or norm.

    The Prefill projection packer also copies the non-rotary and latent fields.
    Decode keeps those original views, including the RMSNorm input strides,
    and only combines its two existing contiguous copies into one launch.
    Already-contiguous views retain the original no-copy path and its strides
    and aliases, including singleton rows.
    """
    if (
        query.device.type != "npu"
        or query.ndim != 3
        or key.ndim != 2
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or key.device != query.device
        or query.is_contiguous()
        or key.is_contiguous()
        or query.shape[0] == 0
        or not 0 < query.shape[1] <= _DECODE_ROTARY_MAX_HEADS
        or query.shape[2] != _DECODE_ROTARY_WIDTH
        or key.shape != (query.shape[0], _DECODE_ROTARY_WIDTH)
    ):
        return None
    rows, heads, width = query.shape
    query_out = query.new_empty((rows, heads * width))
    key_out = key.new_empty((rows, width))
    _pack_decode_rotary_inputs[(rows, triton.cdiv(heads, _DECODE_ROTARY_HEAD_BLOCK))](
        query,
        key,
        query_out,
        key_out,
        rows,
        heads,
        width,
        *query.stride(),
        *key.stride(),
        _DECODE_ROTARY_HEAD_BLOCK,
    )
    return query_out, key_out


_DECODE_ROTARY_WIDTH = 64


_DECODE_ROTARY_MAX_HEADS = 128


_DECODE_ROTARY_HEAD_BLOCK = 32


# QuantMLAProlog returns one private BF16 [tokens, 64, 576] projection.
# Eight heads per program amortize phase loads at low decode batch sizes.
_ABSORBED_HEADS = 64
_ABSORBED_WIDTH = 576
_ABSORBED_TILE = 8
_ABSORBED_ROTARY_MAX_ROWS = 511


@triton.jit(do_not_specialize=["length", "ps0", "ps1"])
def _rotate_query_tiles(
    query,
    key,
    positions,
    table,
    k_out,
    length,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ks0: tl.constexpr,
    ps0,
    ps1,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
):
    tiles = HEADS // BLOCK
    pid = tl.program_id(0).to(tl.int64)
    t = pid // tiles
    part = pid % tiles
    lane = tl.arange(0, 32)
    h = ((lane % 3) == 1) & (lane <= 3 * H)
    w = ((lane % 3) == 2) & (lane <= 3 * W)
    pos = positions + t * ps1
    pt = tl.load(pos).to(tl.int64)
    ph = tl.load(pos + ps0).to(tl.int64)
    pw = tl.load(pos + 2 * ps0).to(tl.int64)
    coord = tl.where(h, ph, tl.where(w, pw, pt))
    coord = tl.where(coord < 0, coord + length, coord)
    coord = tl.minimum(tl.maximum(coord, 0), length - 1)
    offset = coord * 64 + lane
    cos = tl.load(table + offset)
    sin = tl.load(table + offset + 32)
    row = (part * BLOCK + tl.arange(0, BLOCK))[:, None]
    dim = tl.arange(0, 64)[None, :]
    qi = tl.load(query + t * qs0 + row * qs1 + dim)
    q1, q2 = tl.split(tl.reshape(qi, (BLOCK, 32, 2)))
    qo = tl.interleave(q1 * cos - q2 * sin, q2 * cos + q1 * sin)
    tl.store(query + t * qs0 + row * qs1 + dim, qo)
    if part == 0:
        ki = tl.load(key + t * ks0 + dim)
        k1, k2 = tl.split(tl.reshape(ki, (1, 32, 2)))
        ko = tl.interleave(k1 * cos - k2 * sin, k2 * cos + k1 * sin)
        tl.store(k_out + t * 64 + dim, ko)


def rotate_absorbed_query_(
    query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor, rope
) -> torch.Tensor | None:
    """Rotate the private absorbed Q tail in place and return a new contiguous K.

    The leading 512 channels of each head and the strided KV buffer are read-only.
    On unsupported layouts, decline before any write. The caller owns the query
    projection exclusively and must not use the original tail afterwards.
    """
    if (
        query.device.type != "npu"
        or query.device != key.device
        or query.device != positions.device
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or query.ndim != 3
        or not 0 < query.shape[0] <= _ABSORBED_ROTARY_MAX_ROWS
        or query.shape[1:] != (_ABSORBED_HEADS, _DECODE_ROTARY_WIDTH)
        or query.stride() != (_ABSORBED_HEADS * _ABSORBED_WIDTH, _ABSORBED_WIDTH, 1)
        or key.shape != (query.shape[0], _DECODE_ROTARY_WIDTH)
        or key.stride() != (_ABSORBED_WIDTH, 1)
        or positions.shape != (3, query.shape[0])
        or positions.dtype not in (torch.int32, torch.int64)
        or not getattr(rope, "mrope_interleaved", False)
        or rope.is_neox_style
        or rope.head_size != _DECODE_ROTARY_WIDTH
        or rope.rotary_dim != _DECODE_ROTARY_WIDTH
        or not hasattr(rope, "_match_cos_sin_cache_dtype")
    ):
        return None
    sections = getattr(rope, "mrope_section", None)
    if not sections or len(sections) != 3 or sum(sections) != _DECODE_ROTARY_WIDTH // 2 or min(sections) < 0:
        return None
    table = rope._match_cos_sin_cache_dtype(query)
    if (
        table.device != query.device
        or table.dtype != query.dtype
        or table.ndim != 2
        or not table.shape[0]
        or table.shape[1] != _DECODE_ROTARY_WIDTH
        or not table.is_contiguous()
    ):
        return None
    rows, heads, _ = query.shape
    result = key.new_empty((rows, _DECODE_ROTARY_WIDTH))
    _rotate_query_tiles[(rows * (heads // _ABSORBED_TILE),)](
        query,
        key,
        positions,
        table,
        result,
        table.shape[0],
        query.stride(0),
        query.stride(1),
        key.stride(0),
        *positions.stride(),
        heads,
        _ABSORBED_TILE,
        *sections[1:],
        num_warps=4,
    )
    return result
