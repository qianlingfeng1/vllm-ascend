# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for paged IndexPool row layout and ordered batch updates.

Load the real data-movement methods without importing the NPU plugin. Encoding
and writes use CPU stand-ins; these tests do not qualify the NPU kernels.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend/models/hy_v4_flash"
INDEX_DIM = 128
RATIO = 4
BLOCK_SIZE = 16


def definitions(filename, names, *, class_name=None):
    tree = ast.parse((ROOT / filename).read_text())
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    result = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in result} == set(names)
    for node in result:
        node.decorator_list = []
        # Replace only the lazy native page-writer import with the CPU writer.
        node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
        for child in ast.walk(node):
            if isinstance(child, ast.If):
                child.body = [n for n in child.body if not isinstance(n, ast.ImportFrom)]
    return result


def load_state():
    namespace = {"torch": torch, "INDEX_DIM": INDEX_DIM, "HAS_TRITON": False}
    methods = definitions("attention.py", {"_gather", "_read_index_rows"}, class_name="AscendHYV4FlashAttention")
    methods += definitions("attention_backend.py", {"_update_decode_pool", "_write_decode_pool"})
    module = ast.Module(body=definitions("cache.py", {"cache_slots"}) + methods, type_ignores=[])
    exec(compile(module, str(ROOT), "exec"), namespace)
    return namespace


def fixture_state(batch, queries, position_ndim, fp8, shared_pages):
    namespace = load_state()
    state = SimpleNamespace(indexer=SimpleNamespace(ratio=RATIO), use_fp8_cache=fp8, kv_storage_width=0)
    state.token_storage_width = (INDEX_DIM + 4 * position_ndim) * (2 if fp8 else 1)
    tables = torch.arange(batch * 4).reshape(batch, 4)
    if shared_pages:
        tables[:] = tables[0]
    # Include empty history, incomplete groups and groups crossing page boundaries.
    lengths = torch.tensor([0, 3, 4, 5, 15, 16, 17, 31, 32, 33, 47, 48] * ((batch + 11) // 12))[:batch]
    cache = torch.zeros(batch * 4 * BLOCK_SIZE, INDEX_DIM + 4 * position_ndim, dtype=torch.bfloat16)
    cache[:, :INDEX_DIM] = torch.arange(cache.shape[0])[:, None] % 97
    coords = torch.arange(cache.shape[0] * position_ndim).reshape(cache.shape[0], position_ndim)
    cache[:, INDEX_DIM:] = coords.contiguous().view(torch.bfloat16)
    cache = cache.view(torch.uint8) if fp8 else cache
    state.decode_index_pages = torch.full((batch * 4 * (BLOCK_SIZE // RATIO), INDEX_DIM), -1.0)
    state.packed_pool = torch.full_like(state.decode_index_pages, -1.0)
    state.encode_calls, state.writes = [], []

    def encode(raw, positions, *, full_graph):
        assert full_graph
        state.encode_calls.append((raw.clone(), positions.clone()))
        # Distinct row weights expose accidental mixing of adjacent requests.
        groups = raw.float().reshape(-1, RATIO, INDEX_DIM)
        pooled = (groups * torch.arange(1, RATIO + 1)[None, :, None]).sum(1)
        offsets = positions if position_ndim == 1 else positions.sum(0)
        return pooled + offsets[::RATIO, None]

    def write(destination, table, keys, first, end):
        state.writes.append((destination is state.decode_index_pages, table.clone(), first.clone(), end.clone()))
        for i, group in enumerate(range(int(first), int(first) + keys.shape[0])):
            if group < int(end):
                slot = int(table[group * RATIO // BLOCK_SIZE]) * (BLOCK_SIZE // RATIO) + group % (BLOCK_SIZE // RATIO)
                destination[slot] = keys[i]

    def copy_pool_keys(cache, table, keys, first, block_size, ratio, *, write: bool, end_group):
        assert write and block_size == BLOCK_SIZE and ratio == RATIO
        write_pool(state.packed_pool, table, keys, first, end_group)

    write_pool = write
    namespace["write_pages"] = lambda keys, pages, table, first, end, block_size: write_pool(
        pages, table, keys, first, end
    )
    state.indexer.encode_keys = encode
    state.ops = SimpleNamespace(copy_pool_keys=copy_pool_keys)
    state._gather = namespace["_gather"]
    for name in ("_read_index_rows", "_update_decode_pool", "_write_decode_pool"):
        setattr(state, name, namespace[name].__get__(state))
    return state, cache, tables, lengths


@pytest.mark.parametrize("batch", [1, 2, 8, 9, 16, 32])
@pytest.mark.parametrize("queries", [1, 6, 9])
@pytest.mark.parametrize("position_ndim", [1, 2])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("shared_pages", [False, True])
def test_batch_matches_scalar_updates(batch, queries, position_ndim, fp8, shared_pages):
    state, cache, tables, lengths = fixture_state(batch, queries, position_ndim, fp8, shared_pages)
    reference, ref_cache, _, _ = fixture_state(batch, queries, position_ndim, fp8, shared_pages)
    # This is the pre-batching algorithm: scalar geometry and one encoder per request.
    for table, length in zip(tables, lengths):
        first = (length - queries).clamp_min(0) // RATIO
        end = length // RATIO
        width = ((queries + RATIO - 1) // RATIO) * RATIO
        history = first * RATIO + torch.arange(width)
        history = history.masked_fill(history >= end * RATIO, 0)
        raw, positions = reference._read_index_rows(ref_cache, table, BLOCK_SIZE, history, position_ndim)
        keys = reference.indexer.encode_keys(raw, positions, full_graph=True)
        reference._write_decode_pool(ref_cache, table, keys, first, end, BLOCK_SIZE)

    state._update_decode_pool(cache, tables, BLOCK_SIZE, lengths, queries, position_ndim)
    assert len(state.encode_calls) == 1
    assert torch.equal(state.packed_pool, reference.packed_pool)
    assert torch.equal(state.decode_index_pages, reference.decode_index_pages)
    assert torch.equal(state.encode_calls[0][0], torch.cat([raw for raw, _ in reference.encode_calls]))
    assert torch.equal(state.encode_calls[0][1], torch.cat([pos for _, pos in reference.encode_calls], dim=-1))
    assert len(state.writes) == len(reference.writes)
    for actual, expected in zip(state.writes, reference.writes):
        assert actual[0] == expected[0]
        assert all(torch.equal(a, b) for a, b in zip(actual[1:], expected[1:]))
    assert torch.equal(cache, ref_cache)


@pytest.mark.parametrize("position_ndim", [1, 2])
@pytest.mark.parametrize("fp8", [False, True])
def test_scalar_nonpaged_fallback(position_ndim, fp8):
    state, cache, tables, lengths = fixture_state(1, 6, position_ndim, fp8, False)
    lengths.fill_(17)
    state.decode_index_pages = None
    state._update_decode_pool(cache, tables[0], BLOCK_SIZE, lengths[0], 6, position_ndim)
    assert len(state.encode_calls) == 1
    assert len(state.writes) == 1


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("batch", [1, 9, 16])
def test_dispatch_preserves_score_fallback_and_cann_tiles(paged, fused, batch):
    tree = ast.parse((ROOT / "attention_backend.py").read_text())
    branch = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "use_paged_pool and layer.use_pd_decode and (layer.ops is triton_ops)"
    )
    for node in ast.walk(branch):
        if isinstance(node, ast.If):
            node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
    updates, scores, tiles = [], [], []
    state = SimpleNamespace(
        use_pd_decode=True,
        ops=object(),
        indexer=SimpleNamespace(ratio=4, budget=511),
        max_model_len=64,
        decode_index_pages=object() if paged else None,
        decode_data_fusions=fused,
        _update_decode_pool=lambda *args: updates.append(args),
    )

    def select_pages(query, weight, pages, table, visible, groups):
        tiles.append(table.shape[0])
        return torch.zeros(table.shape[0], 6, 8, dtype=torch.int64)

    namespace = dict(
        torch=torch,
        layer=state,
        _update_decode_pool=lambda layer, *args: updates.append(args),
        use_paged_pool=True,
        triton_ops=state.ops,
        batch_size=batch,
        num_queries=6,
        query=torch.empty(0),
        cache=object(),
        block_size=16,
        meta=SimpleNamespace(block_table=torch.zeros(batch, 4, dtype=torch.int64)),
        seq_lens=torch.arange(batch),
        positions=torch.zeros(batch * 6),
        logical=torch.zeros(batch, 6),
        index_query=torch.zeros(batch * 6, 1),
        index_weight=torch.zeros(batch * 6, 1),
        logger=SimpleNamespace(info_once=lambda *args: None),
        select_pages=select_pages,
        write_pool_scores=lambda *args: scores.append(args),
        select_pool_candidates=lambda values, *args: torch.zeros(values.shape[0], 8),
        _DECODE_REQUEST_TILE=8,
    )
    module = ast.Module(body=definitions("attention_backend.py", {"_request_tiles"}) + [branch], type_ignores=[])
    exec(compile(module, str(ROOT), "exec"), namespace)
    assert len(updates) == (1 if paged else batch)
    assert len(scores) == (0 if paged else batch)
    assert sum(tiles) == (batch if paged else 0)
    assert all(size <= 8 for size in tiles)
    assert updates[0][1].ndim == (2 if paged else 1)
