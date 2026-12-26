# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check every byte of the FlashMLA ring and packed C8 pages after graph replay."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows import (
    write_c8_rows,
    write_packed_cache_rows,
    write_window_caches,
)

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


def _inputs(n, width):
    # Every encoding of FP8 is present, including negative zero and both NaNs.
    raw = torch.arange(256, dtype=torch.int32).byte().repeat(n, 2).npu()
    scales = torch.rand(n, 4, device="npu")
    rope = torch.randn(n, 576, dtype=torch.bfloat16, device="npu")[:, 512:]
    slots = torch.arange(1, n + 1, dtype=torch.int64, device="npu")
    physical = torch.arange(n, dtype=torch.int32, device="npu")
    ring = torch.randn(n + 4, 576, dtype=torch.bfloat16, device="npu")
    cache = torch.randint(0, 256, (n + 4, width), dtype=torch.uint8, device="npu")
    return raw.view(torch.float8_e4m3fn), scales, rope, slots, ring, physical, cache


@pytest.mark.parametrize("n,width", [(1, 656), (6, 1000), (6, 1024), (12, 1136), (96, 1168)])
def test_window_cache_graph(n, width):
    args = _inputs(n, width)
    payload, scales, rope, slots, ring, physical, cache = args
    assert write_window_caches(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        assert write_window_caches(*args)

    for i in range(7):
        slots.copy_(torch.randperm(n + 3, device="npu")[:n] + 1)
        physical.copy_(torch.randperm(n + 4, dtype=torch.int32, device="npu")[:n])
        if i > 0:
            payload.view(torch.uint8).copy_(torch.randint(0, 256, (n, 512), dtype=torch.uint8, device="npu"))
        rope.copy_(torch.randn(n, 64, dtype=torch.bfloat16, device="npu"))
        if i == 1:
            slots[::2] = -1
        elif i == 2:
            physical[::2] = -1
        elif i == 3:
            slots.fill_(-1)
            physical.fill_(-1)
        elif i > 3:
            scales[:, ::2] = (0.0, float("inf"), float("nan"))[i - 4]
        ref_ring, ref_cache = ring.clone(), cache.clone()
        graph.replay()
        latent = payload.reshape(n, 4, 128).float() * scales.reshape(n, 4, 1)
        rows = torch.cat((latent.flatten(1).bfloat16(), rope), dim=-1)
        write_packed_cache_rows(ref_ring, slots, rows, None, None)
        write_c8_rows(ref_cache, physical, payload, rope, scales)
        assert torch.equal(ring.view(torch.uint8).cpu(), ref_ring.view(torch.uint8).cpu())
        assert torch.equal(cache.cpu(), ref_cache.cpu())


@pytest.mark.parametrize("n,width", [(0, 656), (97, 656), (1, 652), (2, 657), (6, 1172), (6, 1024)])
def test_window_cache_fallback(n, width):
    payload, scales, rope, slots, ring, physical, cache = _inputs(n, width)
    if width == 1024:
        cache = torch.full((n + 4) * width + 1, 23, device="npu", dtype=torch.uint8)[1:].view(n + 4, width)
    before = ring.clone(), cache.clone()
    assert not write_window_caches(payload, scales, rope, slots, ring, physical, cache)
    assert torch.equal(ring.cpu(), before[0].cpu())
    assert torch.equal(cache.cpu(), before[1].cpu())
