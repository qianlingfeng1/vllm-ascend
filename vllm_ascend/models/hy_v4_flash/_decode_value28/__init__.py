# SPDX-License-Identifier: Apache-2.0
"""Optional A5 Q6 projection for the existing deferred-value decode path."""

import atexit
import logging
import os
import struct
from functools import cache

import torch
import torch_npu

from .value_binary import folder, load

logger = logging.getLogger(__name__)


@cache
def _resolve(masked, device_index, pid):
    if not (folder(masked) / "program.json").is_file() or pid != os.getpid():
        return None
    try:
        props = torch.npu.get_device_properties(device_index)
        if (props.name, props.cube_core_num, props.vector_core_num) != ("Ascend950DT_9572", 28, 56):
            return None
        program = load(folder(masked), masked)
    except (ValueError, RuntimeError, ImportError, KeyError, OSError, TypeError, AttributeError, struct.error) as exc:
        logger.warning("Optional HY4 value projection unavailable (%s)", exc)
        return None
    atexit.register(program.close)
    return program


def _eligible(layer):
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.linear import RowParallelLinear

    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.linear import AscendRowParallelLinear
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
    from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

    linear = layer.o_proj
    scheme = getattr(linear.quant_method, "quant_method", None)
    heads = 64 if layer.is_window_layer else 32
    width = heads * 256
    v = layer._decode_value_projection
    w = getattr(linear, "weight", None)
    scale = getattr(linear, "weight_scale", None)
    return (
        layer.use_pd_decode
        and layer.native_decode_attention
        and layer.decode_data_fusions
        and is_950()
        and not torch.npu.is_current_stream_capturing()
        and get_tensor_model_parallel_world_size() == 1
        and not layer.sequence_parallel_output
        and (layer.local_heads, layer.latent_dim, layer.v_dim) == (heads, 512, 256)
        and type(linear) in (RowParallelLinear, AscendRowParallelLinear)
        and linear.tp_size == 1
        and linear.input_is_parallel
        and linear.bias is None
        and linear.return_bias
        and getattr(linear, "out_dtype", None) is None
        and getattr(linear, "custom_op", None) is None
        and type(linear.quant_method) is AscendLinearMethod
        and type(scheme) is AscendW8A8MXFP8DynamicLinearMethod
        and scheme.group_size == 32
        and scheme.dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.MAX_EXPONENT
        and not any(getattr(linear, "mxfp8_tp_padding", (0, 0)))
        and v is not None
        and w is not None
        and scale is not None
        and v.device == w.device == scale.device
        and v.device.type == "npu"
        and v.device.index == torch.npu.current_device()
        and v.shape == (heads, 512, 256)
        and v.dtype == torch.bfloat16
        and w.shape == (width, 3072)
        and w.dtype == torch.float8_e4m3fn
        and scale.shape == (width // 64, 3072, 2)
        and scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and v.is_contiguous()
        and w.is_contiguous()
        and scale.is_contiguous()
        and torch_npu.get_npu_format(w) == 29
        and torch_npu.get_npu_format(scale) in (0, 2)
    )


def pack_value(weight):
    heads = weight.shape[0]
    panels = weight.detach().view(heads, 4, 128, 16, 16).permute(0, 1, 3, 2, 4).contiguous()
    result = torch.empty((heads * 4, 32768), dtype=weight.dtype, device=weight.device)
    result.copy_(panels.view_as(result))
    return result


def pack_output(weight, scale):
    # Every packed row consists of 32 [112 x 32] FP8 blocks and seven
    # [16 x 16 x 2] MX scale blocks. No exponent or mantissa conversion.
    k = weight.shape[0]
    raw = torch_npu.npu_format_cast(weight.detach(), 2).view(torch.uint8)
    packed = torch.zeros((k // 1024, 28, 118272), device=weight.device, dtype=torch.uint8)
    data = packed[:, :, :114688].view(k // 1024, 28, 32, 112, 32)
    scales = packed[:, :, 114688:].view(k // 1024, 28, 7, 16, 16, 2)
    src = scale.detach().view(torch.uint8)
    for first, stop, size, offset in ((0, 24, 112, 0), (24, 28, 96, 2688)):
        count = stop - first
        right = offset + count * size
        panel = raw[:, offset:right].reshape(k // 1024, 32, 32, count, size)
        data[:, first:stop, :, :size].copy_(panel.permute(0, 3, 1, 4, 2))
        exps = src[:, offset:right].reshape(k // 1024, 16, count, size // 16, 16, 2)
        scales[:, first:stop, :size // 16].copy_(exps.permute(0, 2, 3, 1, 4, 5))
    return packed.view(-1, 118272)


def _pointers(layer):
    return tuple(x.data_ptr() for x in (layer._decode_value_projection, layer.o_proj.weight, layer.o_proj.weight_scale))


def prepare(layer):
    """Populate nonpersistent buffers outside capture, preserving graph addresses on reload."""
    prior = getattr(layer, "_value_program", None)
    masked = layer.is_window_layer
    device = layer._decode_value_projection.device
    if prior is None and not (folder(masked) / "program.json").is_file():
        return
    fn = _resolve(masked, device.index, os.getpid()) if _eligible(layer) else None
    if fn is None:
        if prior is not None:
            raise RuntimeError("HY4 value projection changed on reload. Rebuild the captured graphs.")
        return
    packed = {
        "_value_tiles": pack_value(layer._decode_value_projection),
        "_output_tiles": pack_output(layer.o_proj.weight, layer.o_proj.weight_scale),
    }
    if prior is None:
        for name, tensor in packed.items():
            layer.register_buffer(name, tensor, persistent=False)
    else:
        if prior[0] is not fn or prior[1] != _pointers(layer):
            raise RuntimeError("HY4 value graph inputs changed on reload. Rebuild the captured graphs.")
        for name, tensor in packed.items():
            current = getattr(layer, name)
            if current.shape != tensor.shape or current.device != tensor.device or current.dtype != tensor.dtype:
                raise RuntimeError("HY4 value projection storage changed on reload")
            current.copy_(tensor)
    layer._value_program = (fn, _pointers(layer))


def _plain_inference(linear):
    module = torch.nn.modules.module
    return not (
        linear._forward_hooks
        or linear._forward_pre_hooks
        or module._global_forward_hooks
        or module._global_forward_pre_hooks
        or "forward" in vars(linear)
        or "apply" in vars(linear.quant_method)
        or "apply" in vars(linear.quant_method.quant_method)
        or linear._compiled_call_impl is not None
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
    )


def supported(ctx, w, gate, slots):
    heads = 64 if slots is not None else 32
    if not (
        ctx.shape == (6, heads, 512)
        and w.shape == (heads, 512, 256)
        and gate.shape == (6, heads * 256)
        and ctx.device.type == "npu"
        and ctx.device == w.device == gate.device
        and ctx.dtype == w.dtype == gate.dtype == torch.bfloat16
        and gate.is_contiguous()
        and w.is_contiguous()
        and all(
            type(t) is torch.Tensor and torch_npu.get_npu_format(t) in (0, 2)
            for t in (ctx, gate, slots)
            if t is not None
        )
    ):
        return False
    if slots is None:
        return ctx.is_contiguous()
    return (
        slots.shape == (6,)
        and slots.device == ctx.device
        and slots.dtype == torch.int64
        and slots.is_contiguous()
        and ctx.transpose(0, 1).is_contiguous()
    )


def run(fn, ctx, packed_v, gate, slots, packed_o):
    heads = ctx.shape[1]
    if slots is not None:
        x = ctx.transpose(0, 1).view(heads * 6, 512)
        pos = slots.view(torch.int32)
    else:
        x = ctx.view(6, heads * 512)
        pos = torch.empty(12, dtype=torch.int32, device=gate.device)
    q = torch.empty_like(gate, dtype=torch.float8_e4m3fn)
    scales = torch.empty((6, heads * 8), dtype=torch.uint8, device=gate.device)
    y = torch.empty((6, 3072), dtype=torch.bfloat16, device=gate.device)
    fn(x, packed_v, gate, pos, packed_o, q, scales, y)
    return q, scales.view(6, heads * 4, 2), y


def try_project(layer, pending, gate):
    """Called after the existing gate-stream wait and deferred MX eligibility checks."""
    state = getattr(layer, "_value_program", None)
    if not (
        state is not None
        and torch.npu.is_current_stream_capturing()
        and layer.is_window_layer == (pending.slots is not None)
        and pending.weight is layer._decode_value_projection
        and _plain_inference(layer.o_proj)
        and state[1] == _pointers(layer)
        and supported(pending.context, pending.weight, gate, pending.slots)
    ):
        return None
    logger.info("HY4 VO28 captured %s", getattr(layer, "layer_name", type(layer).__name__))
    return run(state[0], pending.context, layer._value_tiles, gate, pending.slots, layer._output_tiles)[2]
