# SPDX-License-Identifier: Apache-2.0
"""Capture-local 9572 iHC boundaries. Preserve every BF16 interface."""
import ctypes as ct
import math
from typing import NamedTuple

import torch
import torch_npu

from . import _RmsArgs, _supported, can_defer, load

FUSE_POST = True
FUSE_CAST = True
FUSE_NEXT = True
RSTD_STRIDE = 1


class _Args28(_RmsArgs):
    _fields_ = [("router", ct.c_uint64)]


class PendingNorm(NamedTuple):
    source: torch.Tensor
    norm: torch.nn.Module

    def restore(self):
        return torch_npu.npu_rms_norm(self.source, self.norm.weight, self.norm.variance_epsilon)[0]


def prepare(layer):
    from vllm_ascend.device.device_config import is_950

    if layer._mega_mhc_params is None or not layer._use_mega_mhc_decode or not is_950():
        return None
    dev = torch.npu.current_device()
    props = torch.npu.get_device_properties(dev)
    if (props.name, props.cube_core_num, props.vector_core_num) != ("Ascend950DT_9572", 28, 56):
        return None
    return load("i28", dev)


def _plain(m):
    return not (
        m._forward_hooks
        or m._forward_pre_hooks
        or m._compiled_call_impl is not None
        or "forward" in vars(m)
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
    )


def _candidate(layer, residual):
    op = getattr(layer, "_ihc_fast28", None)
    stock = getattr(layer, "_ihc_decode_kernel", None)
    return (
        op is not None
        and op.tag == "i28"
        and stock is not None
        and stock.tag == "v5"
        and residual.shape == (6, 4, 3072)
        and residual.device.type == "npu"
        and residual.device.index == op.device == stock.device
        and layer._has_mega_mhc_batch()
        and torch.npu.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
        and ct.sizeof(_Args28) == 176
        and _Args28.router.offset == 168
    )


def _moe(layer):
    from ..moe import AscendFlashMoE

    return type(layer.mlp) is AscendFlashMoE and _plain(layer.mlp) and layer.mlp.combine_output_norm is not None


def defer_post(layer, residual):
    return (
        FUSE_POST
        and _candidate(layer, residual)
        and _moe(layer)
        and _plain(layer.self_attn)
        and can_defer(layer.self_attn)
        and _plain(layer.self_attn.post_proj_norm)
    )


def defer_combine(layer, target, residual):
    return (
        FUSE_NEXT
        and target is not None
        and _candidate(target, residual)
        and target._mega_mhc_attention_params is not None
        and _moe(layer)
    )


def launch(layer, x, residual, gates, first, *, to_attention):
    """Return None before launch on a rejected interface. Never retry a submitted kernel."""
    if not _candidate(layer, residual) or layer._mega_mhc_identity is None:
        return None
    op = layer._ihc_fast28
    identity = layer._mega_mhc_identity[:6]
    if to_attention:
        params = layer._mega_mhc_attention_params
        pre, norm = layer.hc_attn_layer.hc_pre, layer.input_layernorm
    else:
        params = layer._mega_mhc_params
        pre, norm = layer.hc_mlp_layer.hc_pre, layer.post_attention_layernorm
    if not _supported(x, residual, gates, params, identity, first, op.device):
        return None
    scalars = (norm.variance_epsilon, pre.layernorm_epsilon, pre.hc_eps, pre.magnitude)
    if pre.hc_mult != 4 or pre.magnitude != 2.0 or not all(
        math.isfinite(v) and v > 0 for v in (*scalars, first.variance_epsilon)
    ):
        return None
    share = to_attention and layer.self_attn._can_share_ihc_input(x)
    router = not to_attention and FUSE_CAST and getattr(layer.mlp, "_route_pair", None) is not None
    updated = torch.empty_like(residual)
    post = torch.empty_like(gates)
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn if share else torch.bfloat16)
    sx = x.new_empty((6, 48, 2), dtype=torch.uint8) if share else None
    partial = x.new_empty((24, 6, 16), dtype=torch.float32)
    squares = x.new_empty((24, 16), dtype=torch.float32)
    wide = torch.empty_like(x, dtype=torch.float32) if router else None
    inv = x.new_empty((6, RSTD_STRIDE), dtype=torch.float32)
    tensors = (x, residual, gates, *params, identity, updated, post, y, sx, partial, squares)
    args = _Args28(
        *(t.data_ptr() if t is not None else 0 for t in tensors),
        6, int(share), *scalars, first.weight.data_ptr(), inv.data_ptr(), 0,
        first.variance_epsilon, 0, wide.data_ptr() if router else 0,
    )
    op.launch(28, args)
    if share:
        from ..attention import PreparedLinearInput

        y = PreparedLinearInput(y, sx, torch.bfloat16)
    return y, post, updated, wide


def next_boundary(layer, pending):
    x, residual, gates = pending
    if isinstance(x, PendingNorm):
        result = launch(layer, x.source, residual, gates, x.norm, to_attention=True)
        if result is not None:
            return result[:3]
        x = x.restore()
    return layer._mega_mhc_boundary(
        x, residual, gates, layer._mega_mhc_attention_params, layer.hc_attn_layer.hc_pre, layer.input_layernorm
    )


def after_attention(layer, positions, hidden, gates, residual, target):
    result = None
    if defer_post(layer, residual):
        x = layer.self_attn(positions=positions, hidden_states=hidden, _defer_post_norm=True)
        norm = layer.self_attn.post_proj_norm
        result = launch(layer, x, residual, gates, norm, to_attention=False)
        if result is None:
            x = norm(x)
    else:
        x = layer.self_attn(positions=positions, hidden_states=hidden)
    if result is None:
        x, gates, residual = layer._mega_mhc_boundary(
            x, residual, gates, layer._mega_mhc_params, layer.hc_mlp_layer.hc_pre, layer.post_attention_layernorm
        )
        wide = None
    else:
        x, gates, residual, wide = result
    defer = defer_combine(layer, target, residual)
    if defer or wide is not None:
        return layer.mlp(x, _wide=wide, _defer_combine=defer), residual, gates
    return layer.mlp(x), residual, gates
