# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression: precise ReduceMean must not change shape with co-batching."""

import ast
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("rows", [0, 1, 2, 5, 6, 7, 12, 18, 63, 96, 126])
def test_precise_mean_always_reduces_six_rows_with_padded_tail(rows):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/hy_v4_flash/ihc.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_parallel_precise_mean"
    )
    calls = []
    original = torch.mean

    class TorchFacade:
        empty = staticmethod(torch.empty)
        nn = torch.nn

        @staticmethod
        def mean(x, **kwargs):
            calls.append(x.shape[0])
            return original(x, **kwargs)

    namespace = {"torch": TorchFacade, "_PRECISE_MEAN_TILE_ROWS": (6,)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    values = torch.arange(rows * 8, dtype=torch.float32).reshape(rows, 8)
    out = namespace["_parallel_precise_mean"](values, None, list(range(rows)), ())
    assert calls == [6] * ((rows + 5) // 6)
    assert torch.equal(out, values.mean(-1, keepdim=True))


def test_precise_mean_does_not_touch_prefill_holes():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/hy_v4_flash/ihc.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_parallel_precise_mean"
    )
    namespace = {"torch": torch, "_PRECISE_MEAN_TILE_ROWS": (6,)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    values = torch.arange(14 * 8, dtype=torch.float32).reshape(14, 8)
    before = torch.full((14, 1), -1.0)
    selected = [0, 1, 2, 7, 8, 9, 10, 11, 12]
    out = namespace["_parallel_precise_mean"](values, before, selected, ())
    assert out is before
    assert torch.equal(out[selected], values[selected].mean(-1, keepdim=True))
    assert torch.equal(out[[3, 4, 5, 6, 13]], torch.full((5, 1), -1.0))
