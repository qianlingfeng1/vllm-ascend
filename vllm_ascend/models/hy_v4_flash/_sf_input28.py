# SPDX-License-Identifier: Apache-2.0
"""Independent sparse-Q6 input projections. Keep BF16 hidden state and normalized Q for the indexer."""
import logging
import os
import weakref
from typing import NamedTuple

import torch
import torch_npu

from .attention import PreparedLinearInput

_LOG = logging.getLogger(__name__)
_CHOICE = "t28"
_TAG = "t28"
_REUSE = True
_WIDTH = 32
_PAD = False


class _State(NamedTuple):
    packed: tuple
    fn: object
    refs: tuple


def _version(t):
    return None if t.is_inference() else t._version


def _binding(linear, gate):
    from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear

    from vllm_ascend.ops.linear import AscendColumnParallelLinear, AscendReplicatedLinear
    from vllm_ascend.ops.linear_op import CustomLinearOp, CustomReplicatedOp

    op = getattr(linear, "custom_op", None)
    if gate:
        return type(linear) in (ColumnParallelLinear, AscendColumnParallelLinear) and op is None
    if type(linear) not in (ReplicatedLinear, AscendReplicatedLinear):
        return False
    if op is None:
        return True
    return (
        type(linear) is AscendReplicatedLinear
        and type(op) is CustomReplicatedOp
        and op.layer is linear
        and op.quant_method is linear.quant_method
        and op.bias is linear.bias is None
        and op.return_bias is linear.return_bias is True
        and op.skip_bias_add is linear.skip_bias_add is False
        and op.tp_size == linear.tp_size == 1
        and op.tp_rank == linear.tp_rank == 0
        and "apply" not in vars(op)
        and "apply_impl" not in vars(op)
        and op.apply.__func__ is CustomLinearOp.apply
        and op.apply_impl.__func__ is CustomReplicatedOp.apply_impl
    )


def _native(linear, device, width):
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
    from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

    w, sw = linear.weight, linear.weight_scale
    method = linear.quant_method
    impl = getattr(method, "quant_method", None)
    return (
        _binding(linear, width == 8192)
        and linear.tp_size == 1
        and not getattr(linear, "gather_output", False)
        and linear.bias is None
        and linear.return_bias
        and getattr(linear, "out_dtype", None) is None
        and type(method) is AscendLinearMethod
        and type(impl) is AscendW8A8MXFP8DynamicLinearMethod
        and impl.group_size == 32
        and impl.dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.MAX_EXPONENT
        and not any(getattr(linear, "mxfp8_tp_padding", (0, 0)))
        and not linear._forward_hooks
        and not linear._forward_pre_hooks
        and "forward" not in vars(linear)
        and "apply" not in vars(method)
        and "apply" not in vars(impl)
        and "_quantize_input" not in vars(impl)
        and linear._compiled_call_impl is None
        and w.device == sw.device == device
        and w.shape == (3072, width)
        and sw.shape == (48, width, 2)
        and w.dtype == torch.float8_e4m3fn
        and sw.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and w.is_contiguous()
        and sw.is_contiguous()
        and torch_npu.get_npu_format(w) == 29
        and torch_npu.get_npu_format(sw) in (0, 2)
    )


def _eligible(layer, device):
    from vllm.distributed import get_tensor_model_parallel_world_size

    module = torch.nn.modules.module
    if (
        not layer.use_pd_decode
        or not layer.native_decode_attention
        or not layer.decode_data_fusions
        or layer.is_window_layer
        or layer.indexer is None
        or layer.sequence_parallel_output
        or not layer.overlap_attn_output_gate
        or getattr(layer, "_hy4_quant_prolog", None) is not None
        or (layer.local_heads, layer.latent_dim, layer.nope_dim, layer.rope_dim) != (32, 512, 192, 64)
        or get_tensor_model_parallel_world_size() != 1
        or module._global_forward_hooks
        or module._global_forward_pre_hooks
        or layer._forward_hooks
        or layer._forward_pre_hooks
        or device.type != "npu"
        or device.index != torch.npu.current_device()
    ):
        return False
    props = torch.npu.get_device_properties(device)
    limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
    return (
        (props.name, props.cube_core_num, props.vector_core_num) == ("Ascend950DT_9572", 28, 56)
        and (limits["cube_core_num"], limits["vector_core_num"]) == (28, 56)
        and _native(layer.q_a_proj, device, 1024)
        and _native(layer.kv_a_proj_with_mqa, device, 576)
        and (not _REUSE or _native(layer.linear_gate, device, 8192))
    )


def _sources(layer):
    ops = [layer.q_a_proj, layer.kv_a_proj_with_mqa]
    if _REUSE:
        ops.append(layer.linear_gate)
    return tuple(v for m in ops for v in (m.weight, m.weight_scale))


def _stripes(width, padded):
    if padded:
        return [64] * 16 + [48] * 8 + [64] * 2 + [32] * 2
    return [width] * (1600 // width)


def _expand(x, widths, n):
    if n * len(widths) == 1600:
        return x
    y = torch.zeros((x.shape[0], n * len(widths), *x.shape[2:]), device=x.device, dtype=x.dtype)
    start = 0
    for tile, cols in enumerate(widths):
        y[:, tile * n : tile * n + cols].copy_(x[:, start : start + cols])
        start += cols
    return y


def _pack(w1, s1, w2, s2, n, padded):
    widths = _stripes(n, padded)
    count = len(widths)
    w = torch.cat([torch_npu.npu_format_cast(x.detach(), 2).view(torch.uint8) for x in (w1, w2)], dim=1)
    s = torch.cat([x.detach().view(torch.uint8) for x in (s1, s2)], dim=1)
    w = _expand(w, widths, n)
    s = _expand(s, widths, n)
    buf = torch.empty((count, 3, n * 1056), device=w.device, dtype=torch.uint8)
    raw = buf[:, :, : n * 1024].view(count, 3, 32, n, 32)
    raw.copy_(w.reshape(3, 32, 32, count, n).permute(3, 0, 1, 4, 2))
    factors = buf[:, :, n * 1024 :].view(count, 3, n // 16, 16, 16, 2)
    factors.copy_(s.reshape(3, 16, count, n // 16, 16, 2).permute(2, 0, 3, 1, 4, 5))
    if not (
        torch_npu.get_npu_format(buf) in (0, 2)
        and torch.equal(raw.permute(1, 2, 4, 0, 3).reshape(w.shape), w)
        and torch.equal(factors.permute(1, 3, 0, 2, 4, 5).reshape(s.shape), s)
    ):
        raise ValueError("SFA Q-A and KV-A layout verification failed")
    return buf.view(-1, n * 1056)


def _launch(fn, x, sx, packed):
    kwargs = dict(dtype=torch.bfloat16, device=x.device)
    q = torch.empty((6, 1024), **kwargs)
    latent = torch.empty((6, 512), **kwargs)
    pos = torch.empty((6, 64), **kwargs)
    fn(x, sx.view(torch.uint8).view(6, 96), packed, q, latent, pos)
    return q, latent, pos


def _prepare(sources, device):
    from ._sf_program28 import _resolve

    fn = _resolve(os.getpid(), device, os.environ["HY4_SF_INPUT28_DIR"])
    return fn, (_pack(*sources, _WIDTH, _PAD),)


def _project(layer, x, sx, fn, packed):
    return _launch(fn, x, sx, packed[0])


def _equal(x, y):
    return (
        x.dtype == y.dtype
        and x.shape == y.shape
        and x.device == y.device
        and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    )


def _run(layer, hidden, fn, packed):
    x, sx = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=torch.float8_e4m3fn, scale_alg=0)
    values = _project(layer, x, sx, fn, packed)
    gate = PreparedLinearInput(x, sx, hidden.dtype) if _REUSE else hidden
    return values, gate


@torch.no_grad()
def install(layer):
    old = getattr(layer, "_sf_input28", None)
    if old is None and os.getenv("HY4_SF_INPUT28") != _CHOICE:
        return
    try:
        device = layer.q_a_proj.weight.device
        if torch.npu.is_current_stream_capturing() or not _eligible(layer, device):
            raise ValueError("Unexpected MX linear, physical layout or device")
        sources = _sources(layer)
        fn, packed = _prepare(sources[:4], device)
        x = torch.arange(6 * 3072, device="cpu").reshape(6, 3072).remainder_(131).sub_(65)
        x = x.to(device=device, dtype=torch.bfloat16)
        qa, bias1 = layer.q_a_proj(x)
        kv, bias2 = layer.kv_a_proj_with_mqa(x)
        expected = (qa, *kv.split((512, 64), -1))
        actual, gate = _run(layer, x, fn, packed)
        if bias1 is not None or bias2 is not None or not all(_equal(a, b) for a, b in zip(actual, expected, strict=True)):
            raise ValueError("Q-A or KV-A load comparison failed")
        if _REUSE and not _equal(layer.linear_gate(x)[0], layer.linear_gate(gate)[0]):
            raise ValueError("Gate load comparison failed")
        if old is not None:
            if old.fn is not fn or len(packed) != len(old.packed):
                raise RuntimeError("Unexpected sparse projection reload")
            for target, new in zip(old.packed, packed, strict=True):
                if target.shape != new.shape or target.device != new.device:
                    raise RuntimeError("Unexpected sparse projection storage")
                target.copy_(new)
            packed = old.packed
        refs = tuple((weakref.ref(t), t.data_ptr(), _version(t)) for t in sources)
        layer._sf_input28 = _State(packed, fn, refs)
        _LOG.info("HY4 sparse input %s ready %s", _CHOICE, layer.layer_name)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        if old is not None:
            raise RuntimeError("Cannot refresh captured Q-A and KV-A weights") from exc
        _LOG.warning("Keeping original sparse projections %s (%s)", layer.layer_name, exc)


def try_project(layer, hidden, state):
    try:
        if (
            type(hidden) is not torch.Tensor
            or hidden.dtype != torch.bfloat16
            or hidden.shape != (6, 3072)
            or not hidden.is_contiguous()
            or torch_npu.get_npu_format(hidden) not in (0, 2)
            or not torch.npu.is_current_stream_capturing()
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("npu")
            or not _eligible(layer, hidden.device)
        ):
            return None
        for value, (ref, pointer, version) in zip(_sources(layer), state.refs, strict=True):
            if value is not ref() or value.data_ptr() != pointer or _version(value) != version:
                return None
    except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError):
        return None
    out = _run(layer, hidden, state.fn, state.packed)
    _LOG.info("HY4 sparse input %s selected in Q6 graph %s", _CHOICE, layer.layer_name)
    return out
