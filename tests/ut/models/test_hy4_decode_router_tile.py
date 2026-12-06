# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression: a lone DFly request must use the same FP32 GEMM tile as a batch."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def load_gate(batch, calls):
    class BaseGate:
        def forward(self, x):
            calls.append(x.shape[0])
            return x.float().sum(-1, keepdim=True).expand(-1, 2), None

    source = Path(__file__).resolve().parents[3] / "vllm_ascend/models/hy_v4_flash/moe.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashGateLinear")
    cls.bases = [ast.Name(id="BaseGate", ctx=ast.Load())]
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"]
    namespace = {
        "BaseGate": BaseGate,
        "torch": torch,
        "ROUTER_TILE_ROWS": 64,
        "get_flash_attention_metadata": lambda name: batch,
    }
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    exec(compile(module, str(source), "exec"), namespace)
    gate = namespace["FlashGateLinear"]()
    gate.metadata_layer_name = "sparse"
    gate.prefill_router_weight = None
    return gate


@pytest.mark.parametrize(("requests", "rows"), [(1, 1), (1, 6), (2, 12), (3, 18), (16, 96)])
def test_precise_decode_including_one_request_uses_fixed_tile(requests, rows):
    calls = []
    gate = load_gate(SimpleNamespace(precise_decode_reqs=(True,) * requests), calls)
    x = torch.arange(rows * 8, dtype=torch.float32).reshape(rows, 8).bfloat16()
    out, bias = gate.forward(x)
    assert calls == [64] * ((rows + 63) // 64)
    assert out.shape == (rows, 2) and bias is None
    assert torch.equal(out, x.float().sum(-1, keepdim=True).expand(-1, 2))


@pytest.mark.parametrize("flags", [(), (False,), (True, False)])
def test_missing_or_prefill_flags_preserve_fallback(flags):
    calls = []
    gate = load_gate(SimpleNamespace(precise_decode_reqs=flags), calls)
    gate.forward(torch.ones(6, 8, dtype=torch.bfloat16))
    assert calls == [6]
