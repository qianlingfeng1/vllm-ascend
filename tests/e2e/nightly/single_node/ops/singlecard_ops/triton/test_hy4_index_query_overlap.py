# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Layer-local ordering of IndexPool query projections during graph replay."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.hy_v4_flash import attention

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


def _layer(encode):
    return SimpleNamespace(
        indexer=SimpleNamespace(budget=511, ratio=4, encode_queries=encode),
        use_pd_decode=True,
        overlap_attn_output_gate=True,
        sequence_parallel_output=False,
        max_model_len=8192,
    )


@pytest.mark.parametrize("count", [1, 6, 24])
@torch.inference_mode()
def test_query_dependencies_and_replay(monkeypatch, count):
    # Use two different input producers. Let the main stream overwrite an
    # independent temporary before it consumes the projections in each replay.
    factors = []
    streams = []
    context = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(attention, "get_forward_context", lambda: context)

    def encode(h, q, p, *, full_graph, decode_factor_cache):
        assert full_graph and decode_factor_cache[1] == "query"
        factors.append(decode_factor_cache[0])
        streams.append(torch.npu.current_stream().npu_stream)
        return h + q + p[0, :, None], q.sum(dim=1)

    hidden = torch.ones((count + 2, 128), device="npu")
    query = torch.ones_like(hidden)
    positions = torch.arange((count + 2) * 3, device="npu").view(3, -1)
    layer = _layer(encode)
    meta = SimpleNamespace(query_start_loc=(0, count))
    start = attention.AscendHYV4FlashAttention._start_decode_index_query
    assert start(layer, meta, hidden, query, positions) is None
    attention._prefill_index_projection_stream(hidden.device)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        h = hidden * 2
        q = query + 1
        side, x, y = start(layer, meta, h, q, positions)
        temp = h[:count] - q[:count]
        stream.wait_stream(side)
        x.record_stream(stream)
        y.record_stream(stream)
        check = x + temp + y[:, None]
        side2, x2, y2 = start(layer, meta, h, q, positions)
        stream.wait_stream(side2)
        x2.record_stream(stream)
        y2.record_stream(stream)
        check2 = x2 + temp + y2[:, None]
    assert len(streams) == 2 and streams[0] == streams[1] != stream.npu_stream
    assert factors[0] is factors[1]
    for i in range(7):
        hidden.fill_(i)
        query.fill_(i + 2)
        positions.add_(i + 1)
        graph.replay()
        ref = (4 * i + positions[0, :count, None] + 128 * (i + 3)).float().expand(count, 128)
        torch.testing.assert_close(check, ref, rtol=0, atol=0)
        torch.testing.assert_close(check2, ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "flag",
    [
        "use_pd_decode",
        "overlap_attn_output_gate",
        "sequence_parallel_output",
        "_short_indexpool_capture",
        "indexer",
        "max_model_len",
    ],
)
def test_unsupported_query_overlap_skipped(flag):
    layer = _layer(lambda *args: pytest.fail("unexpected encode"))
    setattr(
        layer,
        flag,
        {
            "sequence_parallel_output": True,
            "_short_indexpool_capture": True,
            "indexer": None,
            "max_model_len": 2048,
        }.get(flag, False),
    )
    assert attention.AscendHYV4FlashAttention._start_decode_index_query(layer, None, None, object(), None) is None


@pytest.mark.parametrize(("tokens", "heads"), [(1, 1), (5, 8), (6, 16), (24, 16), (64, 32)])
@torch.inference_mode()
def test_rotated_decode_query(tokens, heads):
    from vllm_ascend.ops.triton.hy_v4_flash import encode_indexpool_fp8 as ops
    from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import native_indexpool_rope

    g = torch.Generator().manual_seed(135 + heads + tokens)
    shape = (tokens, heads, 128)
    phase = torch.randn((tokens, 1, 32), generator=g, dtype=torch.float32) * 307200
    cos, sin = phase.cos().npu(), phase.sin().npu()
    for scale in (1.0, 0.0, 1.0e-5, 64.0):
        q = (torch.randn(shape, generator=g) * scale).bfloat16().npu()
        saved = q.clone()
        raw = q[..., 64:].float()
        rotated = native_indexpool_rope(q[..., :64], raw[..., ::2], raw[..., 1::2], cos, sin, q.dtype, fuse_layout=True)
        ref = ops.encode_indexpool_fp8_fused(rotated)
        actual = ops.try_encode_rotated_queries(q, cos, sin)
        assert actual is not None and actual.dtype == ref.dtype == torch.float32
        assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(q.view(torch.uint8), saved.view(torch.uint8))


@torch.inference_mode()
def test_rotated_decode_query_fallback():
    from vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 import try_encode_rotated_queries

    q = torch.zeros((6, 16, 128), dtype=torch.bfloat16, device="npu")
    x = torch.zeros((6, 1, 32), dtype=torch.float32, device="npu")
    for value in (q[:0], q.float(), q.transpose(0, 1), q[:, :, :64], q.cpu()):
        assert try_encode_rotated_queries(value, x, x) is None
    for y in (x.expand(-1, 16, -1), x.bfloat16(), x[..., :16], x.cpu()):
        assert try_encode_rotated_queries(q, x, y) is None


@pytest.mark.parametrize(
    ("batch", "queries", "page", "axes", "dtype"),
    [(1, 1, 64, 1, torch.int32), (1, 6, 128, 2, torch.int64), (3, 5, 64, 2, torch.int32), (32, 6, 128, 1, torch.int64)],
)
@torch.inference_mode()
def test_indexpool_tail_gather(batch, queries, page, axes, dtype):
    from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_paged_field, tail_fields

    blocks = 6
    g = torch.Generator().manual_seed(875 + batch)
    table = torch.randint(blocks, (batch, blocks + 2), generator=g, dtype=dtype).npu()[:, :blocks]
    cache = torch.randint(256, (page * blocks, 1024), generator=g, dtype=torch.uint8).npu()
    lengths = torch.zeros((batch, 2), device="npu", dtype=dtype)[:, 0]

    def gather():
        return tail_fields(cache, table, page, lengths, queries, 4, 656, 936, axes)

    assert gather() is not None
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        actual = gather()
    for n in (0, 1, 3, 4, queries, page - 1, page, page + 1, page + 5, blocks * page):
        lengths.fill_(n)
        table.copy_(torch.randint(blocks, (batch, blocks), generator=g, dtype=dtype).npu())
        first = (lengths - queries).clamp_min(0) // 4
        end = lengths // 4
        logical = first[:, None] * 4 + torch.arange((queries + 3) // 4 * 4, device="npu")
        logical = logical.masked_fill(logical >= 4 * end[:, None], 0)
        field = gather_paged_field(cache, table, logical, page, 656, 936).view(torch.bfloat16).reshape(-1, 140)
        coords = field[:, 128:].contiguous().view(torch.int64)
        expected = (field[:, :128], coords[:, 0] if axes == 1 else coords.T, first, end)
        graph.replay()
        for result, ref in zip(actual, expected, strict=True):
            assert result.shape == ref.shape and result.dtype == ref.dtype
            assert torch.equal(result.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))
    for n, ratio, start in ((0, 4, 656), (7, 4, 656), (5, 8, 656), (5, 4, 654)):
        assert tail_fields(cache, table, page, lengths, n, ratio, start, 936, axes) is None
