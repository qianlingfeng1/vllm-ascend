# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact graph replay checks for the HY4 BF16 IndexPool read path."""

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import indexpool_cache as pool

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    "block,table_dtype,end_dtype",
    [
        (64, torch.int32, torch.int64),
        (64, torch.int32, torch.int32),
        (128, torch.int64, torch.int32),
        (512, torch.int32, torch.int64),
    ],
)
@torch.inference_mode()
def test_pool_page_read_replay(block, table_dtype, end_dtype):
    tile = block // 4
    capacity = 4096 + 3 * tile
    logical_pages = capacity // tile
    physical_pages = logical_pages - 1
    cache = torch.full((physical_pages * block, 1000), 53, dtype=torch.uint8, device="npu")
    values = torch.randn(physical_pages * block, 32).bfloat16()
    values[::11, 0] = -0.0
    cache.view(torch.bfloat16)[:, -32:].copy_(values)
    # Two logical pages share a physical page. Other entries move between replays.
    mapping = torch.randperm(logical_pages, dtype=table_dtype) % physical_pages
    table = mapping.to("npu")
    end = torch.tensor(1, dtype=end_dtype, device="npu")
    storage = torch.full((2, capacity + 2, 128), 17, dtype=torch.bfloat16, device="npu")
    reference, actual = storage[0, 1:-1], storage[1, 1:-1]

    def run():
        with patch.object(pool, "_supports_pool_page_read", return_value=False):
            pool.copy_pool_keys(cache, table, reference, 0, block, 4, write=False, end_group=end)
        with patch.object(pool, "_read_pool_prefix", wraps=pool._read_pool_prefix) as read:
            pool.copy_pool_keys(cache, table, actual, 0, block, 4, write=False, end_group=end)
            read.assert_called_once()

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    lengths = (capacity, 0, 1, tile - 1, tile, tile + 1, 127, 128, 129, capacity - 1, -1, capacity + 1)
    if block == 512:
        lengths += (31, 32, 33, 63, 64, 65, 95, 96, 97, 159, 160, 161, 193, 225)
    for step, length in enumerate(lengths):
        live = min(max(length, 0), capacity)
        pages = (live + tile - 1) // tile
        current = mapping.roll(step)
        current[pages:] = -1
        table.copy_(current)
        end.fill_(length)
        reference.fill_(-13)
        actual.fill_(29)
        graph.replay()
        torch.npu.synchronize()
        result = actual.cpu().view(torch.uint8)
        assert torch.equal(result, reference.cpu().view(torch.uint8)), length
        expected = values.view(physical_pages, tile, 128).index_select(0, current[:pages].long()).reshape(-1, 128)
        assert torch.equal(result[:live], expected[:live].view(torch.uint8)), length
        assert not result[live:].any(), length
        assert (storage[:, 0].cpu() == 17).all() and (storage[:, -1].cpu() == 17).all()
    assert torch.equal(cache.view(torch.bfloat16)[:, -32:].cpu().view(torch.uint8), values.view(torch.uint8))
