# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check every byte of the FlashMLA ring and packed C8 pages after graph replay."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import copy_c8_rows_to_bf16
from vllm_ascend.ops.triton.hy_v4_flash.pack_attention_projections import rotate_absorbed_query_
from vllm_ascend.ops.triton.hy_v4_flash.window_qkv import make_scale_table, prepare_window_qkv_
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
        cache = torch.full(((n + 4) * width + 1,), 23, device="npu", dtype=torch.uint8)[1:].view(n + 4, width)
    before = ring.clone(), cache.clone()
    assert not write_window_caches(payload, scales, rope, slots, ring, physical, cache)
    assert torch.equal(ring.cpu(), before[0].cpu())
    assert torch.equal(cache.cpu(), before[1].cpu())


@pytest.mark.parametrize(
    "batch,queries,page,width,seed", [(1, 1, 64, 656, False), (1, 6, 64, 1000, True), (2, 6, 128, 1024, True)]
)
def test_window_qkv_graph(batch, queries, page, width, seed):
    """Compare captured ring imports, rotation and C8 publication to the three standalone paths."""
    n = batch * queries
    q = torch.randn(n, 64, 576, dtype=torch.bfloat16, device="npu")
    kv = torch.randn(n, 576, dtype=torch.bfloat16, device=q.device)
    cs = torch.randn(2048, 64, dtype=torch.bfloat16, device=q.device)
    rope = SimpleNamespace(
        mrope_section=[12, 10, 10],
        mrope_interleaved=True,
        is_neox_style=False,
        head_size=64,
        rotary_dim=64,
        _match_cos_sin_cache_dtype=lambda _: cs,
    )
    positions = torch.zeros(3, 2 * n, dtype=torch.int64, device=q.device)[:, ::2]
    slots = torch.full((n,), -1, dtype=torch.int64, device=q.device)
    physical = slots.clone()
    cache = torch.randint(0, 256, (batch * 1024, width), dtype=torch.uint8, device=q.device)
    cache.view(torch.float32)[:, 160:164].fill_(0.03125)
    ring = torch.randn(128 + 768 * batch, 576, dtype=kv.dtype, device=q.device)
    lut = make_scale_table(q.device)
    table = torch.zeros(batch, 1024 // page, device=q.device, dtype=torch.int32)
    history = torch.full((batch, 512), -1, dtype=torch.int64, device=q.device)
    destinations = history.clone()
    extra = dict(table=table, history=history, destinations=destinations, page=page) if seed else {}

    def run(tail):
        return prepare_window_qkv_(
            rope, positions, tail, kv[:, 512:], kv[:, :512], lut, ring, slots, physical, cache, **extra
        )

    # A contiguous Q copy has no 512-channel prefix in the same backing storage.
    # The declined call must leave each external destination intact.
    old = ring.clone(), cache.clone()
    assert not run(q[:, :, 512:].contiguous())
    assert torch.equal(old[0].cpu(), ring.cpu()) and torch.equal(old[1].cpu(), cache.cpu())
    assert run(q[:, :, 512:])
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        assert run(q[:, :, 512:])

    for turn in range(6):
        positions.copy_(torch.randint(0, cs.shape[0], positions.shape, device=q.device))
        positions[0, 0] = -1
        q.normal_()
        kv.normal_()
        if turn == 0:
            kv[:, :128].zero_()
        table.copy_(torch.randperm(table.numel(), dtype=torch.int32, device=q.device).reshape_as(table))
        for i in range(batch):
            end = (511, 512, 768, 821, 17, 960)[(turn + i) % 6]
            logical = torch.arange(queries, device=q.device) + end
            before = torch.arange(512, device=q.device) + end - 512
            if (turn + i) % 3 == 0:
                before.fill_(-1)
            base = 128 + i * 768
            history[i].copy_(before.masked_fill(before < 0, -1))
            destinations[i].copy_((base + before % 768).masked_fill(before < 0, -1))
            span = slice(i * queries, (i + 1) * queries)
            slots[span].copy_(base + logical % 768)
            physical[span].copy_(table[i, logical // page] * page + logical % page)
        if turn % 2:
            slots[-1] = -1
        if turn % 3 == 0:
            physical[0] = -1
        eq, er, ec = q.clone(), ring.clone(), cache.clone()
        if seed:
            copy_c8_rows_to_bf16(ec, table, page, history, destinations, er)
        rotated = rotate_absorbed_query_(eq[:, :, 512:], kv[:, 512:], positions, rope)
        assert rotated is not None
        values, scales = torch_npu.npu_dynamic_block_quant(
            kv[:, :512].contiguous().unsqueeze(1), dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
        )
        assert write_window_caches(values, scales, rotated, slots, er, physical, ec)
        graph.replay()
        for actual, expected in ((q, eq), (cache, ec), (ring, er)):
            assert torch.equal(actual.view(torch.uint8).cpu(), expected.view(torch.uint8).cpu())
