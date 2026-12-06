# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for restoring derived pages before reporting a receive complete."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def load_function(path, name, namespace, cls=None):
    namespace.setdefault("KVConnectorTransferResults", NS)
    nodes = ast.parse((ROOT / path).read_text()).body
    if cls:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls).body
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    for node in ast.walk(fn):
        for field, values in ast.iter_fields(node):
            if isinstance(values, list):
                setattr(node, field, [v for v in values if not isinstance(v, ast.ImportFrom)])
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(ROOT / path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize(("computed", "external", "length"), [(0, 131072, 131072), (64, 65, 129), (0, 0, 0), (3, 0, 3)])
def test_refresh_uses_full_resident_prefix_and_preserves_page_storage(computed, external, length):
    calls = []
    namespace = {"torch": torch, "refresh_pages": lambda *args: calls.append(args)}
    refresh = load_function("vllm_ascend/models/hy_v4_flash/kv_postprocess.py", "refresh_received_indexpool", namespace)
    cache = torch.empty(1, 1, 64, 4, dtype=torch.uint8)
    pages = torch.empty(1)
    layer = NS(indexer=object(), decode_index_pages=pages, kv_cache=cache, cache_width=4)
    ctx = {"sparse": layer, "window": NS(indexer=None, decode_index_pages=None), "other": object()}
    config = NS(compilation_config=NS(static_forward_context=ctx))
    blocks = list(range(1, 2052))
    req = NS(num_computed_tokens=computed, num_external_tokens=external, local_full_block_ids=(blocks,))
    refresh(config, {"sparse": 0, "window": 0, "other": 0, "missing": 0}, req)
    assert len(calls) == bool(length)
    if calls:
        data, target, table, block, seq_len = calls[0]
        assert data.data_ptr() == cache.data_ptr()
        assert target is pages and layer.decode_index_pages is pages
        assert table.dtype == torch.int32 and table.tolist() == blocks[: (length + 63) // 64]
        assert (block, seq_len) == (64, length)


def test_incomplete_table_fails_before_refresh():
    calls = []
    fn = load_function(
        "vllm_ascend/models/hy_v4_flash/kv_postprocess.py",
        "refresh_received_indexpool",
        {"torch": torch, "refresh_pages": lambda *args: calls.append(args)},
    )
    layer = NS(indexer=object(), decode_index_pages=torch.empty(1), kv_cache=torch.empty(1, 1, 64, 4), cache_width=4)
    config = NS(compilation_config=NS(static_forward_context={"sparse": layer}))
    request = NS(num_computed_tokens=64, num_external_tokens=65, local_full_block_ids=([1, 2],))
    with pytest.raises(RuntimeError, match="Incomplete received HY4"):
        fn(config, {"sparse": 0}, request)
    assert not calls


@pytest.mark.parametrize(
    ("finished", "failed", "expected"),
    [
        ({"ok"}, set(), ["ok"]),
        ({"bad"}, {"bad"}, []),
        (set(), {"bad"}, []),
        ({"ok", "bad"}, {"bad"}, ["ok"]),
        (set(), set(), []),
    ],
)
def test_worker_restores_only_successful_completions_before_return(finished, failed, expected):
    calls = []
    cfg = object()
    groups = {"sparse": 0}
    ok, bad = object(), object()
    result = NS(finished_recving=finished, failed_recving=failed)
    worker = NS(
        _recving_thread=NS(get_and_clear_finished_requests=lambda: result),
        _hy4_indexpool_requests={"ok": ok, "bad": bad},
        vllm_config=cfg,
        layer_name_to_group_index=groups,
    )
    fn = load_function(
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py",
        "get_transfer_results",
        {"refresh_received_indexpool": lambda *args: calls.append(args)},
        cls="MooncakePullConnectorWorker",
    )
    assert fn(worker) is result
    assert [x[2] for x in calls] == [ok if k == "ok" else bad for k in expected]
    assert all(x[:2] == (cfg, groups) for x in calls)
    assert set(worker._hy4_indexpool_requests) == {"ok", "bad"} - finished - failed
    assert fn(worker) is result and len(calls) == len(expected)


def test_other_model_and_no_receiver_keep_old_results():
    result = NS(finished_recving={"other"}, failed_recving=set())
    fn = load_function(
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py",
        "get_transfer_results",
        {"KVConnectorTransferResults": lambda: result},
        cls="MooncakePullConnectorWorker",
    )
    assert fn(NS(_recving_thread=None)) is result
    assert (
        fn(NS(_recving_thread=NS(get_and_clear_finished_requests=lambda: result), _hy4_indexpool_requests=None))
        is result
    )
