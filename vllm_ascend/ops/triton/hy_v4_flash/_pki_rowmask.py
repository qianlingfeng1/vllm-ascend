# SPDX-License-Identifier: Apache-2.0
"""Optional row mask for a matched P253 B1 Q6 PA package."""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

PKG = {
    "flashinfer_pool_key_indexer": "3cf39114ecd53b590feaf79e7523c28068a4c16428dfc5fe79c728c7cac2ad96",
    "flashinfer_pool_key_indexer_metadata": "fdbc98ccf72d2c66fc07a557d7d33d260c22725d83dca463ae93282d46248eca",
}


class MaskedPA(NamedTuple):
    lengths: torch.Tensor
    residual: torch.Tensor
    metadata: torch.Tensor


@lru_cache(maxsize=1)
def _paired():
    try:
        from flashinfer import _hy4_pki28 as pair

        if pair.PA_Q6_CORE_GROUPS != 28 or pair.PACKAGE_IDS != PKG:
            return False
        root = Path(pair.__file__).resolve().parent / "data/op_packages"
        for name, digest in PKG.items():
            path = root / digest / "packages/vendors" / name
            if (
                list(root.glob(f"*/packages/vendors/{name}")) != [path]
                or not (path / "op_api/lib/libcust_opapi.so").is_file()
            ):
                return False
        return True
    except (ImportError, AttributeError, OSError):
        return False


@triton.jit
def _stamp_mask(visible, plan, STEP: tl.constexpr):
    row = tl.arange(0, 8)
    pos = tl.load(visible + row * STEP, row < 6, other=0)
    flags = tl.sum(tl.where(pos < 0, 1 << row, 0), axis=0)
    # Public B1 PA plan has no fields between policies (through 117) and tasks (128).
    # Write a single reserved word, without touching any header or validation field.
    tl.store(plan + 120 + row, 0x48594D00 + flags, row == 0)


def mark_pa_rows(state, visible, heads, width, ratio, budget):
    """Stamp the private metadata once per shared decode geometry, on every replay."""
    plan = state[2]
    if not (
        HAS_TRITON
        and visible.shape == (1, 6)
        and (heads, width, ratio, budget) == (16, 128, 4, 511)
        and visible.device.type == "npu"
        and visible.device.index == torch.npu.current_device()
        and visible.dtype in (torch.int32, torch.int64)
        and plan.device == visible.device
        and plan.dtype == torch.int32
        and plan.shape == (2176,)
        and plan.is_contiguous()
        and _paired()
    ):
        return state
    props = torch.npu.get_device_properties(visible.device)
    if props.cube_core_num != 28 or props.vector_core_num < 56:
        return state
    _stamp_mask[(1,)](visible, plan, visible.stride(1), num_warps=1)
    return MaskedPA(*state)
