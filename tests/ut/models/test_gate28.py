# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
import pytest
from vllm_ascend.models.hy_v4_flash import _gate28 as target


@pytest.mark.parametrize("mode", ["ordinary", "alias", "restricted", "reset", "exception"])
def test_private_limit(monkeypatch, mode):
    main, index, existing, private, default = (NS(npu_stream=i) for i in range(5))
    values = {i: (28, 56) for i in range(5)}
    if mode == "restricted":
        values[existing.npu_stream] = (14, 28)
    before = dict(values)
    calls = []

    def read(stream):
        a, b = values[stream.npu_stream]
        return dict(cube_core_num=a, vector_core_num=b)

    def set_limit(stream, cube_num, vector_num):
        calls.append("set")
        assert stream is private
        values[stream.npu_stream] = (cube_num, vector_num)

    def reset(stream):
        calls.append("reset")
        assert stream is private
        values[stream.npu_stream] = (28, 56)

    npu = NS(
        default_stream=lambda device: default,
        get_stream_limit=read,
        set_stream_limit=set_limit,
        reset_stream_limit=reset,
        is_current_stream_capturing=lambda: mode != "ordinary",
    )
    monkeypatch.setattr(target, "torch", NS(npu=npu))
    monkeypatch.setattr(target, "_gate_stream", lambda device: existing if mode == "alias" else private)
    try:
        with target.gate28(0, main, index, existing, (18, 16)) as side:
            if mode in ("reset", "exception"):
                assert side is private and values[private.npu_stream] == (18, 16)
            else:
                assert side is existing and not calls
            if mode == "exception":
                raise OSError("simulated failure")
    except OSError as exc:
        assert mode == "exception" and str(exc) == "simulated failure"
    assert values == before
    assert calls == (["set", "reset"] if mode in ("exception", "reset") else [])
