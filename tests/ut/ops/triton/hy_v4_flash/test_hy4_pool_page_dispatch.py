# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host dispatch for BF16 IndexPool reads, including the full decode graph shape."""

from math import prod
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import indexpool_cache as pool


def _tensor(shape, dtype, *, device=0, contiguous=True):
    tensor = Mock(spec=torch.Tensor)
    tensor.shape = shape
    tensor.ndim = len(shape)
    tensor.dtype = dtype
    tensor.device = SimpleNamespace(type="npu", index=device)
    tensor.numel.return_value = prod(shape)
    tensor.is_contiguous.return_value = contiguous
    return tensor


class TestPoolPageDispatch(TestCase):
    def setUp(self):
        self.cache = _tensor((6513920, 1000), torch.uint8)
        self.rows = _tensor((6513920, 500), torch.bfloat16)
        self.cache.view.return_value = self.rows
        self.table = _tensor((16384,), torch.int32)
        self.keys = _tensor((262144, 128), torch.bfloat16)
        self.end = _tensor((), torch.int64)

    def dispatch(self, *, fast, a5=True, **kwargs):
        args = dict(
            cache=self.cache,
            block_table=self.table,
            keys=self.keys,
            first_group=0,
            block_size=64,
            ratio=4,
            write=False,
            end_group=self.end,
        )
        args.update(kwargs)
        with (
            patch.object(pool, "is_950", return_value=a5),
            patch.object(pool, "triton"),
            patch.object(pool, "_copy_pool_keys") as original,
            patch.object(pool, "_read_pool_prefix") as pages,
        ):
            pool.copy_pool_keys(**args)
            native = original.__getitem__.return_value
            if fast:
                pages.assert_called_once_with(
                    self.rows, args["block_table"], self.keys, args["block_size"], args["end_group"]
                )
                native.assert_not_called()
            else:
                pages.assert_not_called()
                native.assert_called_once()
                return native.call_args.args

    def test_decode_prefix(self):
        self.dispatch(fast=True)
        self.cache.view.assert_called_once_with(torch.bfloat16)
        for block in (64, 128, 512):
            with self.subTest(block=block):
                self.cache = _tensor((4096 * block, 1000), torch.uint8)
                self.rows = _tensor((4096 * block, 500), torch.bfloat16)
                self.cache.view.return_value = self.rows
                self.dispatch(
                    fast=True,
                    block_size=block,
                    block_table=_tensor((1048576 // block,), torch.int64),
                    end_group=_tensor((1,), torch.int32),
                )

    def test_tile_fits_vector_core(self):
        with (
            patch("vllm_ascend.ops.triton.triton_utils.init_device_properties_triton"),
            patch("vllm_ascend.ops.triton.triton_utils.get_vectorcore_num", return_value=56),
            patch.object(pool, "_read_pool_pages") as kernel,
        ):
            for block, tile in ((64, 16), (128, 32), (512, 32)):
                with self.subTest(block=block):
                    pool._read_pool_prefix(self.rows, self.table, self.keys, block, self.end)
                    args = kernel.__getitem__.return_value.call_args.args
                    self.assertEqual(args[5:9], (block, tile, 262144, 56))

    def test_fallback(self):
        for variation in (
            {"a5": False},
            {"first_group": 1},
            {"first_group": _tensor((), torch.int32)},
            {"end_group": None},
            {"end_group": _tensor((2,), torch.int32)},
            {"end_group": _tensor((), torch.int32, device=1)},
            {"end_group": _tensor((), torch.float32)},
            {"ratio": 8},
            {"block_size": 32},
            {"block_table": _tensor((16383,), torch.int32)},
            {"block_table": _tensor((16384,), torch.int32, contiguous=False)},
            {"keys": _tensor((512, 128), torch.bfloat16)},
            {"keys": _tensor((1025, 128), torch.bfloat16)},
            {"keys": _tensor((1024, 128), torch.float32)},
            {"keys": _tensor((1024, 128), torch.bfloat16, contiguous=False)},
        ):
            with self.subTest(**variation):
                self.dispatch(fast=False, **variation)
        self.rows.is_contiguous.return_value = False
        self.dispatch(fast=False)

    def test_page_writes_use_original_kernel(self):
        pages, scales = object(), object()
        args = self.dispatch(fast=False, write=True, c8_pages=(pages, scales))
        self.assertEqual(args[3:5], (pages, scales))
        self.assertEqual(args[13:], (16, True, False, True, True))
