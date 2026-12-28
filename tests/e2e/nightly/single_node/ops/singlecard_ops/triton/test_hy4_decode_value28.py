# SPDX-License-Identifier: Apache-2.0
"""Exercise the optional A5 program against the full native V + gate + O operator chain."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash import _decode_value28 as value

pytestmark = pytest.mark.skipif(not is_950(), reason="Requires Ascend A5")


def same_bytes(left, right):
    assert left.shape == right.shape
    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def reference(ctx, w, gate, slots, weight, scale):
    z = torch_npu.npu_transpose_batchmatmul(ctx, w, perm_x1=(1, 0, 2), perm_y=(1, 0, 2)).reshape_as(gate)
    if slots is not None:
        z.masked_fill_(slots[:, None] < 0, 0)
    q, s = torch_npu.npu_dynamic_mx_quant(z * gate, dst_type=torch.float8_e4m3fn, scale_alg=0)
    output = torch_npu.npu_quant_matmul(
        q,
        weight,
        scale,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=s,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )
    return q, s, output


@pytest.mark.parametrize("masked", [True, False])
@torch.inference_mode()
def test_value_decode_program(masked, monkeypatch):
    if torch.npu.get_device_properties(0).cube_core_num != 28:
        pytest.skip("Requires 9572")
    if not (value.folder(masked) / "program.json").exists():
        pytest.skip("Build the optional local HY4 value programs first")
    heads = 64 if masked else 32
    rng = torch.Generator().manual_seed(12171 + heads)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16).npu()

    w = rand(heads, 512, 256) / 32
    ctx = rand(heads, 6, 512).transpose(0, 1) if masked else rand(6, heads, 512)
    gate = rand(6, heads * 256).sigmoid()
    slots = torch.arange(6, dtype=torch.int64, device="npu") if masked else None
    assert value.supported(ctx, w, gate, slots)
    assert not value.supported(ctx[:5], w, gate[:5], slots)
    assert not value.supported(ctx, w, gate.float(), slots)
    if masked:
        assert not value.supported(ctx, w, gate, slots.int())
        assert not value.supported(ctx.contiguous(), w, gate, slots)
    else:
        assert not value.supported(ctx.transpose(0, 1).contiguous().transpose(0, 1), w, gate, slots)
    source, scale = torch_npu.npu_dynamic_mx_quant(rand(3072, heads * 256), dst_type=torch.float8_e4m3fn, scale_alg=0)
    nd = source.view(torch.uint8).t().contiguous().view(source.dtype)
    weight = torch_npu.npu_format_cast(nd, 29, customize_dtype=torch.float8_e4m3fn)
    scale = scale.transpose(0, 1).contiguous()
    layer = torch.nn.Module()
    layer.is_window_layer = masked
    layer._decode_value_projection = w
    layer.o_proj = torch.nn.Module()
    layer.o_proj.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.o_proj.weight_scale = scale
    layer.o_proj.quant_method = SimpleNamespace(quant_method=SimpleNamespace())
    pending = SimpleNamespace(context=ctx, weight=w, slots=slots)
    program = value._resolve(masked, ctx.device.index, os.getpid())
    assert program is not None
    # This synthetic module has no distributed model configuration.
    monkeypatch.setattr(value, "_eligible", lambda _layer: True)
    value.prepare(layer)
    addresses = layer._value_tiles.data_ptr(), layer._output_tiles.data_ptr()
    assert "_value_tiles" not in layer.state_dict()
    assert "_output_tiles" not in layer.state_dict()
    assert value.try_project(layer, pending, gate) is None
    with layer.o_proj.register_forward_hook(lambda _module, _args, output: output):
        assert not value._plain_inference(layer.o_proj)
    assert value._plain_inference(layer.o_proj)

    def execute():
        return value.run(program, ctx, layer._value_tiles, gate, slots, layer._output_tiles)

    execute()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        output = value.try_project(layer, pending, gate)
        candidate = execute()
    assert output is not None
    for i, magnitude in enumerate((1.0, 0.0, 0.001, 128.0, 1.0)):
        ctx.copy_(rand(*ctx.shape) * magnitude)
        gate.copy_(rand(*gate.shape).sigmoid())
        if slots is not None:
            choices = [0, 1, -1, -(2**32), 2**32, -2]
            slots.copy_(torch.tensor(choices, device=ctx.device, dtype=torch.int64))
            if i == 2:
                slots.fill_(-1)
            elif i == 4:
                slots.zero_()
        if i == 3:
            w.copy_(rand(*w.shape) / 16)
            raw_scale = scale.view(torch.uint8)
            raw_scale.copy_(raw_scale.flip(0))
            value.prepare(layer)
            assert addresses == (layer._value_tiles.data_ptr(), layer._output_tiles.data_ptr())
        expected = reference(ctx, w, gate, slots, weight, scale)
        graph.replay()
        for actual, ref in zip(candidate, expected, strict=True):
            same_bytes(actual, ref)
        same_bytes(output, expected[2])
