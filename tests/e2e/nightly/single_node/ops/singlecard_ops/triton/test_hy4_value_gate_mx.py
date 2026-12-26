# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the value projection at the input to the native MXFP8 linear."""

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash.value_gate_mx import value_gate_mx

pytestmark = pytest.mark.skipif(not is_950(), reason="Requires Ascend A5")


@pytest.mark.parametrize(
    ("rows", "heads", "masked"),
    [(1, 32, False), (5, 64, True), (6, 32, False), (6, 64, True), (8, 64, True), (9, 32, False), (12, 64, True)],
)
@torch.inference_mode()
def test_projection_matches_dynamic_mx(rows, heads, masked):
    g = torch.Generator().manual_seed(0x5A1 + heads * rows)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32).bfloat16().npu()

    w = rand(heads, 512, 256)
    ctx = rand(heads, rows, 512).transpose(0, 1) if masked else rand(rows, heads, 512)
    gate = rand(rows, heads * 256).sigmoid()
    slots = torch.arange(rows, dtype=torch.int64, device="npu") if masked else None
    assert value_gate_mx(ctx, w, gate, slots) is not None
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        candidate = value_gate_mx(ctx, w, gate, slots)
    for n, scale in enumerate((1.0, 0.0, 0.001, 128.0)):
        ctx.copy_(rand(*ctx.shape) * scale)
        gate.copy_(rand(*gate.shape).sigmoid())
        if slots is not None:
            slots.copy_(torch.arange(rows, dtype=torch.int64, device="npu") - n)
        x = torch_npu.npu_transpose_batchmatmul(ctx, w, perm_x1=(1, 0, 2), perm_y=(1, 0, 2)).reshape_as(gate)
        if slots is not None:
            x.masked_fill_(slots[:, None] < 0, 0)
        ref = torch_npu.npu_dynamic_mx_quant(x * gate, dst_type=torch.float8_e4m3fn, scale_alg=0)
        graph.replay()
        for a, b in zip(candidate, ref, strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@torch.inference_mode()
def test_projection_fallback():
    x = torch.empty((6, 32, 512), device="npu", dtype=torch.bfloat16)
    w = torch.empty((32, 512, 256), device="npu", dtype=torch.bfloat16)
    gate = torch.zeros((6, 32 * 256), device="npu", dtype=torch.bfloat16)
    assert value_gate_mx(x[:0], w, gate[:0]) is None
    assert value_gate_mx(x, w, gate.float()) is None
    assert value_gate_mx(x, w, gate, gate[:, 0]) is None
    assert value_gate_mx(x, w[..., ::2], gate) is None
    assert value_gate_mx(x, w, gate, torch.arange(6)) is None
