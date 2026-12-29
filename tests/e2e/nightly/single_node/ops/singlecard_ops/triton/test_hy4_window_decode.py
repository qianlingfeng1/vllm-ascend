# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare HY4 SWA decode kernels against the separate cache and gate operations."""

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows import write_window_caches

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


def _reference(latent, key):
    codes, scales = torch_npu.npu_dynamic_block_quant(
        latent.contiguous().unsqueeze(1), dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    packed = pack_c8_components(codes, key.contiguous(), scales)
    x = codes.float().reshape(-1, 4, 128) * scales.reshape(-1, 4, 1)
    return codes, scales, packed, torch.cat((x.flatten(1).bfloat16(), key), dim=1)


@pytest.mark.parametrize("width", [656, 1000])
@torch.inference_mode()
def test_window_dual_write_independent_padding(width):
    kv = torch.randn(6, 576, dtype=torch.bfloat16, device="npu")
    key = kv[:, 512:]
    codes, scales, packed, bf16 = _reference(kv[:, :512], key)
    slots = torch.tensor([4, -1, 2, -1, 5, 6], device="npu")
    physical = torch.tensor([-1, 1, 4, -1, 3, 5], device="npu")
    ring = torch.full((7, 576), 7, device="npu", dtype=torch.bfloat16)
    cache = torch.full((7, width), 123, device="npu", dtype=torch.uint8)
    expected_ring, expected_cache = ring.cpu(), cache.cpu()
    for i, (dst, page) in enumerate(zip(slots.tolist(), physical.tolist())):
        if dst >= 0:
            expected_ring[dst] = bf16[i].cpu()
        if page >= 0:
            expected_cache[page].zero_()
            expected_cache[page, :656] = packed[i].cpu()
    assert write_window_caches(codes, scales, key, slots, ring, physical, cache)
    assert torch.equal(cache.cpu(), expected_cache)
    assert torch.equal(ring.view(torch.uint8).cpu(), expected_ring.view(torch.uint8))


@pytest.mark.parametrize("page", [64, 128])
@torch.inference_mode()
def test_window_rotation_and_cold_history(page):
    from types import SimpleNamespace

    from vllm_ascend.ops.triton.hy_v4_flash.window_qkv import make_scale_table, prepare_window_qkv_

    device = torch.device("npu:0")
    kv = torch.randn(6, 576, dtype=torch.bfloat16, device=device)
    q = torch.randn(6, 64, 576, dtype=torch.bfloat16, device=device)
    original = q.clone()
    factors = torch.zeros(6, 64, device=device, dtype=q.dtype)
    factors[:, 32:] = 1
    rope = SimpleNamespace(
        is_neox_style=False,
        mrope_interleaved=True,
        mrope_section=[16, 8, 8],
        head_size=64,
        rotary_dim=64,
        _match_cos_sin_cache_dtype=lambda _: factors,
    )
    positions = torch.arange(6, device=device).repeat(3, 1)
    slots = torch.arange(128, 134, device=device)
    physical = torch.arange(6, device=device)
    cache = torch.zeros(2 * page, 656, device=device, dtype=torch.uint8)
    ring = torch.zeros(256, 576, device=device, dtype=q.dtype)
    history = torch.full((1, 512), -1, device=device, dtype=torch.int64)
    history[0, -1] = 0
    destinations = history.clone()
    destinations[0, -1] = 140
    table = torch.ones(1, 1, device=device, dtype=torch.int32)

    def rotate(x):
        return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)

    _, _, packed, rows = _reference(kv[:, :512], rotate(kv[:, 512:]))
    cache[page].copy_(packed[2])
    lut = make_scale_table(device)

    def prepare():
        return prepare_window_qkv_(
            rope,
            positions,
            q[:, :, 512:],
            kv[:, 512:],
            kv[:, :512],
            lut,
            ring,
            slots,
            physical,
            cache,
            table=table,
            history=history,
            destinations=destinations,
            page=page,
        )

    rope.is_neox_style = True
    before = cache.clone()
    assert not prepare()
    assert torch.equal(cache, before) and torch.equal(q, original) and not ring.count_nonzero()
    rope.is_neox_style = False
    assert prepare()
    assert torch.equal(q[..., :512], original[..., :512])
    assert torch.equal(q[..., 512:], rotate(original[..., 512:]))
    assert torch.equal(cache[:6], packed)
    assert torch.equal(ring[128:134].view(torch.uint8), rows.view(torch.uint8))
    assert torch.equal(ring[140].view(torch.uint8), rows[2].view(torch.uint8))


@pytest.mark.parametrize("tokens", [24, 48, 96])
@torch.inference_mode()
def test_window_head_major_projection(tokens):
    from vllm_ascend.models.hy_v4_flash.flashmla import project_window
    from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import head_bmm

    heads = torch.randn(64, tokens, 512, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(64, 512, 256, dtype=heads.dtype, device=heads.device)
    for context in (heads.transpose(0, 1), heads.transpose(0, 1).contiguous()):
        expected = head_bmm(context, weight)
        actual = project_window(context, weight)
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("tokens", [24, 48, 96])
@torch.inference_mode()
def test_window_gate_masks_before_multiplication(tokens):
    from vllm_ascend.ops.triton.hy_v4_flash.window_decode import masked_gate

    slots = torch.arange(tokens, device="npu")
    slots[::3] = -1
    x = torch.randn(tokens, 16384, dtype=torch.bfloat16, device="npu")
    x[::3] = float("nan")
    gate = torch.randn_like(x).sigmoid()
    expected = x.masked_fill(slots[:, None] < 0, 0) * gate
    assert torch.equal(masked_gate(x, gate, slots).view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("batch", [4, 8, 16])
@pytest.mark.parametrize("seeded", [True, False])
@torch.inference_mode()
def test_window_plan_reordered_partial_and_padded_requests(batch, seeded):
    from vllm_ascend.ops.triton.hy_v4_flash.window_decode import build_window_plan

    lengths = torch.tensor([0, 517, 769, 307200] * (batch // 4), dtype=torch.int32)
    owners = torch.arange(batch).flip(0)
    owners[0] = -1
    mapping = torch.arange(batch * 6).view(batch, 6)
    mapping[1, 3:] = -1
    mapping[2, 0] = -1
    flags = torch.arange(batch, dtype=torch.int32) % 2
    result = build_window_plan(lengths.npu(), owners.npu(), mapping.flatten().npu(), flags.npu() if seeded else None)
    assert result is not None
    end = lengths.long() - 6
    origin = (end - 511).clamp_min(0) // 128
    base = 1 + owners[:, None] * 6
    live = (mapping >= 0) & (owners[:, None] >= 0)
    used = live.sum(dim=1)
    table = base + (origin[:, None] + torch.arange(6)) % 6
    slots = base * 128 + (end[:, None] + torch.arange(6)) % 768
    expected = [
        torch.arange(batch + 1, dtype=torch.int32) * 6,
        used.int(),
        (end - origin * 128 + used).clamp_min(0).masked_fill(used == 0, 0).int(),
        table.masked_fill(~live[:, :1], 0).int(),
        slots.masked_fill(~live, -1).flatten(),
    ]
    if seeded:
        history = end[:, None] - 512 + torch.arange(512)
        invalid = (history < 0) | (flags[:, None] == 0) | (used[:, None] == 0)
        expected.extend([history.masked_fill(invalid, -1), (base * 128 + history % 768).masked_fill(invalid, -1)])
    else:
        assert result[5:] == (None, None)
    for actual, reference in zip(result, expected):
        torch.testing.assert_close(actual.cpu(), reference, atol=0, rtol=0)


@torch.inference_mode()
def test_window_gate_rejects_mismatched_quantization():
    from types import SimpleNamespace

    from vllm_ascend.models.hy_v4_flash.quant_mla_prolog import can_share_gate_input
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

    hidden = torch.empty(24, 3072, device="npu", dtype=torch.bfloat16)
    scheme = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    scheme.dynamic_mx_quant_scale_alg = 0
    gate = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=scheme),
        bias=None,
        gather_output=False,
        weight=SimpleNamespace(device=hidden.device, shape=(3072, 16384), dtype=torch.float8_e4m3fn),
        weight_scale=SimpleNamespace(dtype=torch.uint8),
        _forward_hooks={},
        _forward_pre_hooks={},
    )
    assert can_share_gate_input(gate, hidden)
    scheme.dynamic_mx_quant_scale_alg = 1
    assert not can_share_gate_input(gate, hidden)
    scheme.dynamic_mx_quant_scale_alg = 0
    gate._forward_hooks[1] = object()
    assert not can_share_gate_input(gate, hidden)
