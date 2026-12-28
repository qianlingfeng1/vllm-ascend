# SPDX-License-Identifier: Apache-2.0
"""Limit only newly allocated private gate streams during graph capture."""
from contextlib import contextmanager
from functools import lru_cache
import torch


@lru_cache(maxsize=8)
def _gate_stream(device):
    return torch.npu.Stream(device=device)


def _pair(values):
    return values["cube_core_num"], values["vector_core_num"]


@contextmanager
def gate28(device, main, index, existing, quota=(20,40)):
    npu = torch.npu
    if not (
        npu.is_current_stream_capturing()
        and all(hasattr(npu, k) for k in ("get_stream_limit", "set_stream_limit", "reset_stream_limit"))
    ):
        yield existing
        return
    stream = _gate_stream(device)
    others = (main, index, existing, npu.default_stream(device))
    if any(stream.npu_stream == old.npu_stream for old in others):
        yield existing
        return
    before = _pair(npu.get_stream_limit(stream))
    if before != (28, 56) or _pair(npu.get_stream_limit(existing)) != (28, 56):
        yield existing
        return
    try:
        npu.set_stream_limit(stream, cube_num=quota[0], vector_num=quota[1])
        if _pair(npu.get_stream_limit(stream)) != quota:
            raise RuntimeError("Unexpected private HY4 gate stream limit")
        yield stream
    finally:
        npu.reset_stream_limit(stream)
        if _pair(npu.get_stream_limit(stream)) != before:
            raise RuntimeError("Private HY4 gate stream limit did not reset")
