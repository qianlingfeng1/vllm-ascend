# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Device equality tests for strided history pages, local tails and causal masks."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.hy_v4_flash.dfly_attention import dfly_physical_slots
from vllm_ascend.ops.triton.hy_v4_flash.dfly_slots import fused_dfly_slots

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("batch,width", [(1, 1), (1, 5), (5, 8), (4, 3), (14, 5), (16, 5), (32, 5), (63, 6), (128, 5)])
def test_dfly_slots_exact(batch, width, page):
    gen = torch.Generator().manual_seed(1024)
    ncols = 16384
    ids = torch.randint(-4096, ncols * page, (batch, width, 2048 + width), generator=gen)
    ids[:, 0, :5] = torch.tensor([-1, 0, page - 1, page, ncols * page - 1])
    if batch > 1:
        ids[-1, 0, :2048] = -1
    first = (torch.arange(batch * width).reshape(batch, width) + 131072).npu()
    ids[:, :, -width:] = (torch.arange(width) + 131072).masked_fill(
        torch.arange(width)[None, :] > torch.arange(width)[:, None], -1
    )
    ids = ids.npu()
    table = torch.randint(0, 65536, (batch, ncols + 7), generator=gen, dtype=torch.int32).npu()[:, :ncols]
    h = ids[:, 0, :2048]
    local = ids[:, :, -width:]
    start = first[:, :1, None]
    actual = fused_dfly_slots(h, local, start, table, page)
    expected = dfly_physical_slots(h, (local - start).masked_fill(local < 0, -1), table, page)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert fused_dfly_slots(h[:, :-1], local, start, table, page) is None
    assert fused_dfly_slots(h, local, start, table, 13) is None
    assert fused_dfly_slots(h, local, start, table.long(), page) is None


@pytest.mark.parametrize("cols", [1, 37, 2401, 8192])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_dfly_slots_dynamic_graph(cols, dtype):
    # Replay new page maps, anchors, masked rows and non-contiguous tails
    # without recapturing. The reference builds the expected rows on CPU.
    batch, width, page = 2, 5, 128
    gen = torch.Generator().manual_seed(101)
    table = torch.zeros((batch, cols + 1), device="npu", dtype=torch.int32)[:, :cols]
    raw = torch.zeros((batch, width, 2048 + width), device="npu", dtype=dtype)
    anchors = torch.zeros((batch, width), device="npu", dtype=torch.int64)
    history = raw[:, 0, :2048]
    tail = raw[:, :, -width:]
    start = anchors[:, :1, None]

    def run():
        return fused_dfly_slots(history, tail, start, table, page)

    assert run() is not None
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        result = run()
    for step in range(8):
        src = torch.randint(-page, cols * page, raw.shape, generator=gen, dtype=dtype)
        pages = torch.randint(0, 98371, table.shape, generator=gen, dtype=table.dtype)
        pos = torch.randint(64, 1 << 20, (batch, 1), generator=gen) + torch.arange(width)
        local = (
            pos[:, None, :]
            .expand(-1, width, -1)
            .masked_fill(torch.arange(width)[None, :] > torch.arange(width)[:, None], -1)
        )
        src[:, :, -width:] = local.to(dtype)
        src[0, 0, :4] = torch.tensor([-1, 0, page - 1, cols * page - 1])
        if step % 2:
            src[-1].fill_(-1)
        raw.copy_(src)
        anchors.copy_(pos)
        table.copy_(pages)
        graph.replay()
        expected = torch.full((batch, width, 1, 2176), -1, dtype=torch.int32)
        logical = src[:, 0, :2048].long()
        slots = pages.gather(1, logical.clamp_min(0) // page) * page + logical % page
        expected[:, :, 0, 128:] = slots.masked_fill(logical < 0, -1)[:, None]
        offsets = src[:, :, -width:].long()
        expected[:, :, 0, :width] = (offsets - pos[:, :1, None]).masked_fill(offsets < 0, -1)
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


def test_dfly_slots_decline():
    history = torch.zeros(1, 2048, dtype=torch.int64, device="npu")
    first = history[:, :1, None]
    pages = torch.zeros(1, 2, device="npu", dtype=torch.int32)
    tail = torch.zeros(1, 5, 10, device="npu", dtype=torch.int64)
    assert fused_dfly_slots(history, tail[:, :, ::2], first, pages, 128) is None
    assert fused_dfly_slots(history, tail, first, pages, 128) is None
    assert fused_dfly_slots(history, tail[:, :, :5], first.cpu(), pages, 128) is None
    assert fused_dfly_slots(history, tail[:, :, :5], first, pages[:, :0], 128) is None
    assert fused_dfly_slots(history, tail[:, :, :5], first, pages, 256) is None
    assert fused_dfly_slots(history.cpu(), tail[:, :, :5], first, pages, 128) is None
    assert not history.count_nonzero() and not tail.count_nonzero() and not pages.count_nonzero()
