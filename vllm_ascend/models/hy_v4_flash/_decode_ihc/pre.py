# SPDX-License-Identifier: Apache-2.0
"""Attention-only standalone pre-iHC when no preceding residual can be merged."""

import ctypes as ct
import math

import torch


class _Prefix(ct.Structure):
    _fields_ = [(k, ct.c_uint64) for k in ("x", "flat", "square", "mean", "inv")] + [
        ("rows", ct.c_uint32),
        ("eps", ct.c_float),
    ]


class _Tail(ct.Structure):
    _fields_ = [
        (k, ct.c_uint64)
        for k in (
            "x",
            "mixes",
            "mean",
            "scales",
            "bias",
            "gamma",
            "output",
            "gate",
            "weighted",
            "bf16",
            "rstd",
            "probability",
        )
    ] + [
        ("rows", ct.c_uint32),
        ("norm_eps", ct.c_float),
        ("gate_eps", ct.c_float),
        ("magnitude", ct.c_float),
        ("debug_inverse", ct.c_uint64),
        ("hc_eps", ct.c_float),
        ("reserved", ct.c_uint32),
    ]


def _nd(t, shape, dtype, device):
    import torch_npu

    return (
        isinstance(t, torch.Tensor)
        and t.shape == shape
        and t.dtype == dtype
        and t.device == device
        and t.is_contiguous()
        and t.data_ptr() % 32 == 0
        and torch_npu.get_npu_format(t) == 2
    )


def prepare(layer, x, prefix, tail):
    """Keep the original FP32 projection, per-row order, and precise worker streams."""
    if not (
        ct.sizeof(_Prefix) == 48
        and ct.sizeof(_Tail) == 128
        and prefix.tag == "x30"
        and tail.tag == "t37"
        and isinstance(x, torch.Tensor)
        and x.ndim == 3
        and 1 <= x.shape[0] <= 12
        and x.device.type == "npu"
        and x.device.index == prefix.device == tail.device == torch.npu.current_device()
        and torch.npu.is_current_stream_capturing()
        and _nd(x, (x.shape[0], 4, 3072), torch.bfloat16, x.device)
    ):
        return None
    from vllm_ascend.ops.layernorm import AscendRMSNorm

    from ..ihc import FlashHCPreLayer, precise_row_mean

    pre, norm = layer.hc_attn_layer.hc_pre, layer.input_layernorm
    if not (
        type(pre) is FlashHCPreLayer
        and pre._can_fuse_decode_tail(x)
        and type(norm) is AscendRMSNorm
        and not getattr(norm, "bias_loaded", False)
        and getattr(norm, "has_weight", True)
        and getattr(norm, "_forward_method", None) == norm.forward_oot
        and not any(getattr(m, k, None) for m in (pre, norm) for k in ("_forward_hooks", "_forward_pre_hooks"))
        and pre.hc_mult == 4
        and pre.magnitude == 2.0
        and _nd(pre.hc_scale, (2,), torch.float32, x.device)
        and _nd(pre.hc_base, (8,), torch.float32, x.device)
        and _nd(norm.weight, (3072,), torch.bfloat16, x.device)
        and all(math.isfinite(v) and v > 0 for v in (pre.layernorm_epsilon, pre.hc_eps, norm.variance_epsilon))
    ):
        return None

    n = x.shape[0]
    workers = pre.inverse_rms_workers
    if n >= 6 and not workers:
        return None
    flat = x.new_empty((n, 12288), dtype=torch.float32)
    square = torch.empty_like(flat)
    prefix.launch(n * 4, _Prefix(x.data_ptr(), flat.data_ptr(), square.data_ptr(), 0, 0, n, pre.layernorm_epsilon))
    if n == 1:
        mean = square.mean(-1, keepdim=True)
    elif n < 6:
        mean = torch.cat([v.mean(-1, keepdim=True) for v in square.split(1, dim=0)], dim=0)
    else:
        mean = precise_row_mean(square, None, list(range(n)), workers)
    mixes = pre.hc_fn(flat)[0]
    if not (_nd(mixes, (n, 8), torch.float32, x.device) and _nd(mean, (n, 1), torch.float32, x.device)):
        return None

    y = x.new_empty((n, 3072))
    gate = mixes.new_empty((n, 4))
    values = (x, mixes, mean, pre.hc_scale, pre.hc_base, norm.weight, y, gate)
    args = _Tail(
        *(t.data_ptr() for t in values),
        0,
        0,
        0,
        0,
        n,
        norm.variance_epsilon,
        pre.hc_eps,
        pre.magnitude,
        0,
        pre.layernorm_epsilon,
        0,
    )
    tail.launch(n, args)
    return y, gate, x
