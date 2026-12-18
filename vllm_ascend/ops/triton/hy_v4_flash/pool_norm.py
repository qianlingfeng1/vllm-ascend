# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pool norm."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import torch_npu
from vllm.models.hy_v4_flash.amd.indexpool_ops import gated_pool
from vllm.triton_utils import tl, triton

from vllm_ascend import envs
from vllm_ascend.device.device_config import is_950


def pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps):
    values = F.linear(raw.float(), value_weight)
    gates = F.linear(raw.float(), gate_weight)
    return gated_pool(values, gates, ape, norm_weight, eps).to(raw.dtype)


@triton.jit
def _pool_norm_kernel(projected, ape, gamma, output, ratio: tl.constexpr, width: tl.constexpr, epsilon: tl.constexpr):
    group = tl.program_id(0)
    token = tl.arange(0, ratio)
    col = tl.arange(0, width)
    offset = (group * ratio + token[:, None]) * (2 * width) + col[None, :]
    value = tl.load(projected + offset)
    gate = tl.load(projected + offset + width) + tl.load(ape + token[:, None] * width + col[None, :])
    probability = tl.exp(gate - tl.max(gate, 0)[None, :])
    probability = probability / tl.sum(probability, 0)[None, :]
    pooled = tl.sum(value * probability, 0)
    inverse = tl.rsqrt(tl.sum(pooled * pooled, 0) / width + epsilon)
    gain = tl.load(gamma + col)
    tl.store(output + group * width + col, (pooled * inverse) * gain)


@lru_cache(maxsize=32)
def _pool_workspace(device, stream, groups):
    # Each launch contains complete groups only. No state spans launches.
    return (
        torch.empty((2, groups * 4, 256), device=device, dtype=torch.float32),
        torch.ones((1, 1), device=device, dtype=torch.int32),
        torch.zeros((1,), device=device, dtype=torch.int32),
    )


def pool_norm(raw, projection, ape, gamma, epsilon):
    groups, ratio, width = raw.shape
    if (groups, ratio, width) != (16, 4, 128) or not envs.VLLM_ASCEND_HY4_KEYPOOL or not is_950():
        return _original_norm(raw, projection, ape, gamma, epsilon)
    state, table, pos = _pool_workspace(raw.device, torch.npu.current_stream().npu_stream, groups)
    wk, gate = projection.split(width, dim=0)
    keys = torch.ops._C_ascend.key_pool(
        raw.float().reshape(1, -1, width).contiguous(), wk, gate, ape, state, table, pos, cmp_ratio=ratio
    ).reshape(groups, width)
    return torch_npu.npu_rms_norm(keys, gamma, epsilon=epsilon)[0].to(raw.dtype)


def _original_norm(raw, projection, ape, gamma, epsilon):
    groups, ratio, width = raw.shape
    projected = torch.nn.functional.linear(raw.flatten(0, 1).float(), projection)
    output = torch.empty((groups, width), device=raw.device, dtype=raw.dtype)
    _pool_norm_kernel[(groups,)](
        projected,
        ape,
        gamma,
        output,
        ratio,
        width,
        epsilon,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["rows", "epsilon"])
def _index_pool_mean_square(keys, stats, rows, epsilon, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    valid = row < rows
    key = tl.load(keys + row[:, None] * 128 + channel[None, :], valid[:, None], other=0).to(tl.float32)
    mean = tl.sum(key * key, axis=1) * (1.0 / 128.0)
    tl.store(stats + row, mean + epsilon, valid)


def token_key_norm_inverse(keys, epsilon):
    rows = keys.shape[0]
    stats = torch.empty(rows, dtype=torch.float32, device=keys.device)
    tile = 16
    _index_pool_mean_square[(triton.cdiv(rows, tile),)](keys, stats, rows, epsilon, tile, enable_fp_fusion=False)
    return stats.rsqrt()


@triton.jit(do_not_specialize=["rows", "epsilon"])
def _index_pool_weighted_stats(values, probabilities, output, stats, rows, epsilon, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    source = row[:, None] * 512 + channel[None, :]
    valid = row < rows
    live = valid[:, None]
    p0 = tl.load(values + source, live, other=0) * tl.load(probabilities + source, live, other=0)
    p1 = tl.load(values + source + 128, live, other=0) * tl.load(probabilities + source + 128, live, other=0)
    p2 = tl.load(values + source + 256, live, other=0) * tl.load(probabilities + source + 256, live, other=0)
    p3 = tl.load(values + source + 384, live, other=0) * tl.load(probabilities + source + 384, live, other=0)
    # The four-lane CANN reduction pairs opposite lanes before the final add.
    pooled = (p0 + p2) + (p1 + p3)
    mean = tl.sum(pooled * pooled, axis=1) * (1.0 / 128.0)
    tl.store(stats + row, mean + epsilon, valid)
    tl.store(output + row[:, None] * 128 + channel[None, :], pooled, live)


def pool_with_inverse_norm(values, probabilities, epsilon):
    rows = values.shape[0]
    pooled = torch.empty((rows, 128), dtype=torch.float32, device=values.device)
    stats = torch.empty(rows, dtype=torch.float32, device=values.device)
    tile = 16
    _index_pool_weighted_stats[(triton.cdiv(rows, tile),)](
        values, probabilities, pooled, stats, rows, epsilon, tile, enable_fp_fusion=False
    )
    return pooled, stats.rsqrt()
