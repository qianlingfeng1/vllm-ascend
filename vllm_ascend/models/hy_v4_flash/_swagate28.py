# SPDX-License-Identifier: Apache-2.0
"""Optional Q6 SWA gate retaining the native BF16 output and sigmoid boundary."""

import atexit
import json
import logging
import os
import weakref
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import torch
import torch_npu

_LOG = logging.getLogger(__name__)
_TAG = "g26"
_TILE = 64
_K = 3072
_N = 16384


class _State(NamedTuple):
    packed: torch.Tensor
    program: object
    sources: tuple


def _version(t):
    return None if t.is_inference() else t._version


def _native(layer):
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    from vllm_ascend.ops.linear import AscendColumnParallelLinear
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
    from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

    linear = layer.linear_gate
    scheme = getattr(linear.quant_method, "quant_method", None)
    module = torch.nn.modules.module
    w = linear.weight
    sw = linear.weight_scale
    return (
        layer.use_pd_decode
        and layer.native_decode_attention
        and layer.decode_data_fusions
        and layer.is_window_layer
        and layer.use_flashmla_window
        and layer.overlap_attn_output_gate
        and layer.indexer is None
        and not layer.sequence_parallel_output
        and layer._hy4_quant_prolog is not None
        and (layer.window, layer.local_heads, layer.v_dim) == (512, 64, 256)
        and get_tensor_model_parallel_world_size() == 1
        and type(linear) in (ColumnParallelLinear, AscendColumnParallelLinear)
        and linear.tp_size == 1
        and not linear.gather_output
        and linear.bias is None
        and linear.return_bias
        and getattr(linear, "out_dtype", None) is None
        and getattr(linear, "custom_op", None) is None
        and type(linear.quant_method) is AscendLinearMethod
        and type(scheme) is AscendW8A8MXFP8DynamicLinearMethod
        and scheme.group_size == 32
        and scheme.dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.MAX_EXPONENT
        and not any(getattr(linear, "mxfp8_tp_padding", (0, 0)))
        and not linear._forward_hooks
        and not linear._forward_pre_hooks
        and not module._global_forward_hooks
        and not module._global_forward_pre_hooks
        and "forward" not in vars(linear)
        and "apply" not in vars(linear.quant_method)
        and "apply" not in vars(scheme)
        and linear._compiled_call_impl is None
        and w.device.type == "npu"
        and w.device.index == torch.npu.current_device()
        and w.device == sw.device
        and w.shape == (_K, _N)
        and sw.shape == (_K // 64, _N, 2)
        and w.dtype == torch.float8_e4m3fn
        and sw.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and w.is_contiguous()
        and sw.is_contiguous()
        and torch_npu.get_npu_format(w) == 29
        and torch_npu.get_npu_format(sw) in (0, 2)
    )


def _target(device):
    try:
        props = torch.npu.get_device_properties(device)
        limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
        return (
            (props.name, props.cube_core_num, props.vector_core_num) == ("Ascend950DT_9572", 28, 56)
            and limits["cube_core_num"] >= 28
            and limits["vector_core_num"] >= 56
        )
    except (TypeError, RuntimeError, ValueError, AttributeError, KeyError):
        return False


@lru_cache(maxsize=None)
def _program(pid, device, directory):
    import cannbotdsl as dsl

    if pid != os.getpid() or device.index != torch.npu.current_device():
        raise ValueError("Unexpected SWA kernel device")
    if os.getenv("CANNBOTDSL_NPU_ARCH", "dav-3510") != "dav-3510":
        raise ValueError("Unrecognized A5 compiler target")
    root = Path(directory)
    record = root / "build.json"
    binary = root / "gate.so"
    side = root / "gate.so.meta.json"
    for path in (record, binary, side):
        if not path.is_file() or path.resolve() != path:
            raise ValueError("Expected an absolute local kernel path without symlinks")
    if sha256(record.read_bytes()).hexdigest() != "211145bdbee1be97bbe3cb24d5508093e9c8ff6aa6c157218374ef2348d0063f":
        raise ValueError("Unrecognized SWA build manifest")
    info = json.loads(record.read_bytes())
    if (
        info["tag"] != _TAG
        or str(dsl.__version__) != info["version"]
        or info["kernel"] != "f501ef4fabc0536cdd87a3562c654c49afcd85554d3b892446625ff0b7b1678b"
        or sha256(binary.read_bytes()).hexdigest() != info["host"]
        or sha256(side.read_bytes()).hexdigest() != info["metadata"]
    ):
        raise ValueError("Unexpected SWA kernel or ABI metadata")
    program = dsl.load(str(binary))
    if (
        program.contract_digest != info["abi"]
        or program.symbol_name != info["symbol"]
        or program.host_abi_version != 9
    ):
        program.close()
        raise ValueError("Unexpected SWA launch contract")
    atexit.register(program.close)
    return program


def _load(device):
    return _program(os.getpid(), device, os.environ["HY4_SWAGATE28_DIR"])


def _pack(weight, scale):
    raw = torch_npu.npu_format_cast(weight.detach(), 2).view(torch.uint8)
    src = scale.detach().view(torch.uint8)
    # Each GM panel stores 32 MX blocks of width 32 and one exponent per block.
    n = _TILE
    panels = torch.empty((_N // n, 3, n * 1056), device=weight.device, dtype=torch.uint8)
    data = panels[:, :, : n * 1024].view(_N // n, 3, 32, n, 32)
    data.copy_(raw.reshape(3, 32, 32, _N // n, n).permute(3, 0, 1, 4, 2))
    factors = panels[:, :, n * 1024 :].view(_N // n, 3, n // 16, 16, 16, 2)
    factors.copy_(src.reshape(3, 16, _N // n, n // 16, 16, 2).permute(2, 0, 3, 1, 4, 5))
    if not (
        torch_npu.get_npu_format(panels) in (0, 2)
        and torch.equal(data.permute(1, 2, 4, 0, 3).reshape(raw.shape), raw)
        and torch.equal(factors.permute(1, 3, 0, 2, 4, 5).reshape(src.shape), src)
    ):
        raise ValueError("Invalid SWA gate panel layout")
    return panels.view(-1, n * 1056)


def _launch(program, x, sx, packed):
    result = torch.empty((6, _N), device=x.device, dtype=torch.bfloat16)
    program(x, sx.view(torch.uint8).view(6, _K // 32), packed, result)
    return result


@torch.no_grad()
def install(layer):
    from .attention import PreparedLinearInput

    old = getattr(layer, "_swagate28", None)
    if old is None and os.environ.get("HY4_SWAGATE28") != _TAG:
        return
    try:
        if torch.npu.is_current_stream_capturing() or not _native(layer):
            raise ValueError("Unsupported SWA gate binding")
        linear = layer.linear_gate
        device = linear.weight.device
        if not _target(device):
            raise ValueError("Expected 9572 with 28 Cube and 56 Vector")
        program = _load(device)
        packed = _pack(linear.weight, linear.weight_scale)
        x = torch.arange(6 * _K, dtype=torch.float32, device="cpu").remainder_(251).sub_(125).view(6, _K)
        x = x.to(device=device, dtype=torch.bfloat16)
        q, sx = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=0)
        ref, bias = linear(PreparedLinearInput(q, sx, x.dtype))
        actual = _launch(program, q, sx, packed)
        if (
            bias is not None
            or ref.shape != actual.shape
            or ref.dtype != actual.dtype
            or not torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))
        ):
            raise ValueError("SWA gate failed BF16 load comparison")
        if old is not None:
            if old.program is not program or old.packed.shape != packed.shape or old.packed.device != device:
                raise RuntimeError("Incompatible captured SWA gate reload")
            old.packed.copy_(packed)
            packed = old.packed
        refs = tuple((weakref.ref(t), t.data_ptr(), _version(t)) for t in (linear.weight, linear.weight_scale))
        layer._swagate28 = _State(packed, program, refs)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        if old is not None:
            raise RuntimeError("Cannot refresh captured SWA gate weights") from exc
        _LOG.warning("Keeping original SWA gate (%s)", exc)
        return
    _LOG.info("HY4 SWA gate %s ready %s", _TAG, linear.prefix)


def project(layer, prepared, state):
    x, sx = prepared.quantized, prepared.scale
    if (
        type(x) is not torch.Tensor
        or type(sx) is not torch.Tensor
        or x.device != sx.device
        or x.device != state.packed.device
        or x.shape != (6, _K)
        or sx.shape not in ((6, 48, 2), (6, 96))
        or x.dtype != torch.float8_e4m3fn
        or sx.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or prepared.output_dtype != torch.bfloat16
        or not torch.npu.is_current_stream_capturing()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
        or not _target(x.device)
        or not _native(layer)
        or not all(v.is_contiguous() and torch_npu.get_npu_format(v) in (0, 2) for v in (x, sx))
    ):
        return None
    gate = layer.linear_gate
    for t, (ref, pointer, version) in zip((gate.weight, gate.weight_scale), state.sources, strict=True):
        if t is not ref() or t.data_ptr() != pointer or _version(t) != version:
            return None
    out = _launch(state.program, x, sx, state.packed)
    _LOG.info("HY4 SWA gate %s selected in Q6 graph %s", _TAG, gate.prefix)
    return out
