# SPDX-License-Identifier: Apache-2.0
"""HY4 replicated shared experts must not move SP, TP or LoRA work to an auxiliary stream."""

from contextlib import nullcontext
from types import SimpleNamespace as Record
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.fused_moe import fused_moe as mod


@pytest.fixture
def local(monkeypatch):
    shared = Record(
        shared_expert_input_size=3072,
        multistream_overlap=False,
        _megamoe_shared_weights_disposed=False,
        parallel_mode=lambda: mod.SharedExpertParallelMode.TENSOR_PARALLEL,
        _select_mlp_path=lambda: mod.SharedExpertMLPPath.W8A8_MXFP_LINEAR,
        lora_context=None,
    )
    cfg = Record(enable_fused_mc2=0)
    tp = Record(world_size=1)
    runner = Record(
        overlap_local_shared=True,
        ascend_shared_experts=shared,
        is_internal_router=False,
        _shared_gate_add_enabled=False,
        _megamoe_shared_expert_fused=False,
        moe_config=Record(tp_group=tp),
        routed_experts=Record(),
        layer_name="moe",
    )
    x = Record(shape=(6, 3072), ndim=2, dtype=torch.bfloat16, device=Record(type="npu"))
    monkeypatch.setattr(mod, "get_ascend_config", lambda: cfg)
    monkeypatch.setattr(mod, "get_moe_comm_type_for_layer", lambda *_: mod.MoECommType.MC2)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    return runner, x, cfg


@pytest.mark.parametrize(
    "group,attr,value",
    [
        (0, "overlap_local_shared", False),
        (0, "_megamoe_shared_expert_fused", True),
        (0, "is_internal_router", True),
        (0, "_shared_gate_add_enabled", True),
        (1, "dtype", torch.float16),
        (1, "ndim", 3),
        (1, "shape", (9, 3072)),
        (1, "shape", (0, 3072)),
        (1, "shape", (6, 1536)),
        (1, "device", Record(type="cpu")),
        (2, "enable_fused_mc2", 1),
        (3, "world_size", 2),
        (4, "multistream_overlap", True),
        (4, "parallel_mode", lambda: None),
        (4, "_select_mlp_path", lambda: None),
        (4, "_megamoe_shared_weights_disposed", True),
        (4, "lora_context", object()),
        (5, "_ascend_moe_lora_context", object()),
    ],
)
def test_rejections(local, group, attr, value):
    runner, x, cfg = local
    can = mod.AscendMoERunner._can_run_local_shared
    assert can(runner, x)
    setattr(
        (runner, x, cfg, runner.moe_config.tp_group, runner.ascend_shared_experts, runner.routed_experts)[group],
        attr,
        value,
    )
    assert not can(runner, x)


def test_capture_only(local, monkeypatch):
    runner, x, _ = local
    can = mod.AscendMoERunner._can_run_local_shared
    assert not can(runner, None)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    assert not can(runner, x)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(mod, "get_moe_comm_type_for_layer", lambda *_: None)
    assert not can(runner, x)


def test_stream_dependencies(local, monkeypatch):
    runner, _, _ = local
    main = Mock()
    aux = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(mod, "shared_experts_calculation_stream", lambda: aux)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext(stream))
    runner.ascend_shared_experts.forward = Mock(return_value=Mock())
    inp = Record(hidden_states=Mock(), is_gathered=False)
    out = mod.AscendMoERunner._submit_local_shared(runner, inp)
    aux.wait_stream.assert_called_once_with(main)
    inp.hidden_states.record_stream.assert_called_once_with(aux)
    out.record_stream.assert_called_once_with(main)
    runner.ascend_shared_experts.forward.assert_called_once()
