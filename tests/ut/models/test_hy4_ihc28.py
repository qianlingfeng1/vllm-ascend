# SPDX-License-Identifier: Apache-2.0
"""No NPU required. Exercise fallback, cross-layer dispatch, and exception ownership."""
from types import SimpleNamespace as NS
import pytest
from vllm_ascend.models.hy_v4_flash._decode_ihc import fast28 as m


class Layer:
    def __init__(self):
        self.self_attn = Attention()
        self.hc_mlp_layer = self.hc_attn_layer = NS(hc_pre=object())
        self._mega_mhc_attention_params = self._mega_mhc_params = object()
        self.post_attention_layernorm = self.input_layernorm = object()
        self._mega_mhc_boundary = self.boundary
        self.log = []

    def mlp(self, x, **kwargs):
        self.log.append(("mlp", x, kwargs))
        return "mlp"

    def boundary(self, x, residual, gates, *args):
        self.log.append(("stock", x, residual, gates))
        return "stock", "gate", "state"


class Attention:
    def __init__(self):
        self.events = []

    def __call__(self, **args):
        return "raw" if args.get("_defer_post_norm") else self.post_proj_norm("raw")

    def post_proj_norm(self, x):
        self.events.append(x)
        return "normed"


@pytest.mark.parametrize("mode", ["skip", "decline", "fuse", "failure"])
def test_post(monkeypatch, mode):
    layer = Layer()
    monkeypatch.setattr(m, "defer_post", lambda *args: mode != "skip")
    monkeypatch.setattr(m, "defer_combine", lambda *args: mode == "fuse")

    def launch(layer_, x, res, gate, first, *, to_attention):
        assert not to_attention and layer_ is layer and x == "raw" and mode != "skip"
        if mode == "failure":
            raise OSError("device failed")
        if mode == "fuse":
            return "fused", "gate", "state", "wide"

    monkeypatch.setattr(m, "launch", launch)
    try:
        out = m.after_attention(layer, 1, 2, 3, 4, object())
    except OSError:
        assert mode == "failure" and not layer.log and not layer.self_attn.events
        return
    assert mode != "failure"
    assert out == ("mlp", "state", "gate")
    if mode == "fuse":
        assert not layer.self_attn.events
        assert layer.log == [("mlp", "fused", {"_wide": "wide", "_defer_combine": True})]
    else:
        assert layer.self_attn.events == ["raw"]
        assert layer.log == [("stock", "normed", 4, 3), ("mlp", "stock", {})]


@pytest.mark.parametrize("mode", ["skip", "decline", "fuse"])
def test_next(monkeypatch, mode):
    log = []

    def norm(x, w, eps):
        log.append((x, w, eps))
        return ("normalized",)

    monkeypatch.setattr(m, "torch_npu", NS(npu_rms_norm=norm))
    layer = Layer()
    gamma = NS(weight=33, variance_epsilon=0.1)
    hidden = "input" if mode == "skip" else m.PendingNorm("input", gamma)

    def launch(layer_, x, res, gate, first, *, to_attention):
        assert layer_ is layer and x == "input" and first is gamma and to_attention
        if mode == "fuse":
            return 1, 2, 3, None

    monkeypatch.setattr(m, "launch", launch)
    out = m.next_boundary(layer, (hidden, "old", "post"))
    if mode == "fuse":
        assert out == (1, 2, 3) and not layer.log and not log
    else:
        assert out == ("stock", "gate", "state")
        assert layer.log == [("stock", "input" if mode == "skip" else "normalized", "old", "post")]
        assert log == ([] if mode == "skip" else [("input", 33, 0.1)])


@pytest.mark.parametrize("props,eligible", [((28, 56), True), ((32, 64), False), ((28, 64), False)])
def test_shape(monkeypatch, props, eligible):
    calls = []
    op = NS(tag="i28", device=0)
    v = NS(name="Ascend950DT_9572", cube_core_num=props[0], vector_core_num=props[1])
    monkeypatch.setattr(m, "load", lambda *args: calls.append(args) or op)
    monkeypatch.setattr(m, "torch", NS(npu=NS(current_device=lambda: 0, get_device_properties=lambda _: v)))
    import sys

    monkeypatch.setitem(sys.modules, "vllm_ascend.device.device_config", NS(is_950=lambda: True))
    layer = NS(_mega_mhc_params=(1,), _use_mega_mhc_decode=True)
    assert (m.prepare(layer) is op) == eligible
    assert calls == ([("i28", 0)] if eligible else [])
