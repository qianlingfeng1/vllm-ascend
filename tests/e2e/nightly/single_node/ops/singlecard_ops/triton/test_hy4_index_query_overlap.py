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
