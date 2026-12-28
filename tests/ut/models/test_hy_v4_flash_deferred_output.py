# SPDX-License-Identifier: Apache-2.0
"""Only skip initialization for verified full coverage of dense graph descriptors."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.hy_v4_flash.attention import (
    AscendHYV4FlashAttention as Attention,
)


@pytest.mark.parametrize(
    "lengths,offsets,rows,prefill,ok",
    [
        (1, (0, 6), 6, (), True),
        (1, (0, 1), 1, (False,), True),
        (2, (0, 6, 12), 12, (False, False), True),
        (2, (0, 6, 12), 12, (False, True), False),
        (0, (0,), 0, (), False),
        (1, (1, 6), 6, (), False),
        (1, (0, 5), 6, (), False),
        (2, (0, 6, 11), 11, (), False),
        (3, (0, 4, 6, 12), 12, (), False),
        (1, (0, 0), 0, (), False),
        (2, (0, 0, 6), 6, (), False),
        (0, (0,), 4, (), False),
        (1, (0, 2, 6), 6, (), False),
        (None, (0, 6), 6, (), False),
    ],
)
def test_coverage(lengths, offsets, rows, prefill, ok):
    meta = SimpleNamespace(
        query_start_loc=offsets,
        prefill_reqs=prefill,
        decode_seq_lens=None if lengths is None else torch.empty(lengths, dtype=torch.int32),
    )
    assert Attention._covers_output(meta, rows) is ok
    assert not Attention._covers_output(None, rows)
