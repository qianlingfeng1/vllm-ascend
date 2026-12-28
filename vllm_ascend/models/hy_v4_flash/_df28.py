# SPDX-License-Identifier: Apache-2.0
"""Optional five-query BF16 DFly gate/up projection for Ascend 9572."""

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

_TAG = "s96"
_K = 3072
_N = 18432
_LOGGER = logging.getLogger(__name__)


class _Prepared(NamedTuple):
    source: weakref.ReferenceType
    address: int
    version: int | None
    weight: torch.Tensor
    program: object


def _version(t):
    return None if t.is_inference() else t._version


def _nd(t):
    code = torch_npu.get_npu_format(t)
    return code == 2 or str(code).split(".")[-1] in ("ND", "FORMAT_ND")


def _target(device):
    if device.type != "npu":
        return False
    try:
        if device.index != torch.npu.current_device():
            return False
        props = torch.npu.get_device_properties(device)
        limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
        return (
            props.name == "Ascend950DT_9572"
            and props.cube_core_num == 28
            and props.vector_core_num == 56
            and limits["cube_core_num"] >= 28
            and limits["vector_core_num"] >= 56
        )
    except (TypeError, RuntimeError, ValueError, AttributeError, KeyError):
        return False


def _standard(linear):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, UnquantizedLinearMethod

    from vllm_ascend.ops.linear import AscendMergedColumnParallelLinear, AscendUnquantizedLinearMethod

    module = torch.nn.modules.module
    return (
        type(linear) in (MergedColumnParallelLinear, AscendMergedColumnParallelLinear)
        and type(linear.quant_method) in (UnquantizedLinearMethod, AscendUnquantizedLinearMethod)
        and linear.tp_size == 1
        and linear.weight.dtype == torch.bfloat16
        and linear.weight.shape == (_N, _K)
        and linear.weight.device.type == "npu"
        and linear.weight.is_contiguous()
        and _nd(linear.weight)
        and linear.bias is None
        and linear.return_bias
        and getattr(linear, "out_dtype", None) is None
        and getattr(linear, "custom_op", None) is None
        and not getattr(linear, "gather_output", False)
        and not getattr(linear, "precast_fp32_weight", False)
        and not linear._forward_hooks
        and not linear._forward_pre_hooks
        and not module._global_forward_hooks
        and not module._global_forward_pre_hooks
        and "forward" not in vars(linear)
        and "apply" not in vars(linear.quant_method)
        and linear._compiled_call_impl is None
    )


@lru_cache(maxsize=None)
def _program(pid, device, directory):
    import cannbotdsl as dsl

    if pid != os.getpid() or device.index != torch.npu.current_device():
        raise ValueError("Unexpected DFly kernel device")
    if os.getenv("CANNBOTDSL_NPU_ARCH", "dav-3510") != "dav-3510":
        raise ValueError("Unrecognized A5 compiler target")
    root = Path(directory)
    record = root / "build.json"
    binary = root / "up.so"
    side = root / "up.so.meta.json"
    for path in (record, binary, side):
        if not path.is_file() or path.resolve() != path:
            raise ValueError("Expected an absolute local kernel path without symlinks")
    if sha256(record.read_bytes()).hexdigest() != "b8d3745fffdf5591e5e2e15960b79321d5a0cc3c20b4e567f36143abea50a9e7":
        raise ValueError("Unrecognized DFly build manifest")
    info = json.loads(record.read_bytes())
    if (
        info["tag"] != _TAG
        or str(dsl.__version__) != info["version"]
        or info["kernel"] != "af3180eaa009b50f56fb52391d2c6ed43de32e98f65f44dc6d1fd537d36fa200"
        or sha256(binary.read_bytes()).hexdigest() != info["host"]
        or sha256(side.read_bytes()).hexdigest() != info["metadata"]
    ):
        raise ValueError("Unexpected DFly kernel or ABI metadata")
    program = dsl.load(str(binary))
    if (
        program.contract_digest != info["abi"]
        or program.symbol_name != info["symbol"]
        or program.host_abi_version != 9
    ):
        program.close()
        raise ValueError("Unexpected DFly launch contract")
    atexit.register(program.close)
    return program


def _load(device):
    return _program(os.getpid(), device, os.environ["HY4_DF28_DIR"])


def _pack(w):
    # GM panels for this specialization, in reduction order within each column tile.
    logical = w.reshape(192, 96, 6, 32, 16).permute(0, 2, 3, 1, 4)
    dense = logical.contiguous()
    packed = torch.empty((1152, 49152), device=w.device, dtype=w.dtype)
    packed.copy_(dense.view(packed.shape))
    if not _nd(packed):
        raise ValueError("DFly projection needs a contiguous ND storage descriptor")
    restored = packed.view(logical.shape).permute(0, 3, 1, 2, 4).reshape(w.shape)
    if not torch.equal(restored.view(torch.uint8), w.view(torch.uint8)):
        raise ValueError("DFly gate/up layout failed byte comparison")
    return packed


def _apply(program, x, weight):
    out = torch.empty((5, _N), device=x.device, dtype=x.dtype)
    program(x, weight, out)
    return out


def _prepare(linear):
    w = linear.weight
    program = _load(w.device)
    packed = _pack(w.detach())
    # Use deterministic input without advancing the model's RNG.
    x = torch.arange(5 * _K, dtype=torch.float32).remainder_(113).sub_(56).view(5, _K)
    x = x.to(device=w.device, dtype=w.dtype)
    expected, bias = linear(x)
    actual = _apply(program, x, packed)
    if (
        bias is not None
        or actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    ):
        raise ValueError("DFly gate/up projection failed byte comparison at load")
    return _Prepared(weakref.ref(w), w.data_ptr(), _version(w), packed, program)


@torch.no_grad()
def install(draft):
    """Publish only a complete set. Reload keeps captured addresses unchanged."""
    layers = [layer.mlp for layer in draft.layers]
    previous = [getattr(mlp, "_hy4_ffn28", None) for mlp in layers]
    reload = any(old is not None for old in previous)
    if not reload and os.getenv("HY4_DF28") != _TAG:
        return
    try:
        if (
            len(layers) != 5
            or any(not _standard(mlp.gate_up_proj) for mlp in layers)
            or not all(_target(mlp.gate_up_proj.weight.device) for mlp in layers)
            or torch.npu.is_current_stream_capturing()
        ):
            raise ValueError("Unrecognized DFly model, hardware quota or capture state")
        prepared = [_prepare(mlp.gate_up_proj) for mlp in layers]
        if reload:
            for old, new in zip(previous, prepared, strict=True):
                if (
                    old is None
                    or old.weight.shape != new.weight.shape
                    or old.weight.device != new.weight.device
                    or old.program is not new.program
                ):
                    raise ValueError("Incompatible DFly gate/up reload")
            for i, (old, new) in enumerate(zip(previous, prepared, strict=True)):
                old.weight.copy_(new.weight)
                prepared[i] = new._replace(weight=old.weight)
    except (ValueError, TypeError, ImportError, KeyError, OSError, AttributeError, RuntimeError) as exc:
        if reload:
            raise RuntimeError("Cannot refresh a captured DFly projection") from exc
        _LOGGER.warning("Keeping original DFly gate/up projection (%s)", exc)
        return
    for mlp, state in zip(layers, prepared, strict=True):
        mlp._hy4_ffn28 = state
    _LOGGER.info("HY4 DFly gate/up %s ready, 5 layers, BF16 load check passed", _TAG)


def project(mlp, x, state):
    """Return None for any input outside the exact verified graph contract."""
    if (
        type(x) is not torch.Tensor
        or x.shape != (5, _K)
        or x.dtype != torch.bfloat16
        or x.device != state.weight.device
        or not x.is_contiguous()
        or x.storage_offset() != 0
        or torch.is_grad_enabled()
        or not _target(x.device)
        or not torch.npu.is_current_stream_capturing()
        or not _nd(x)
        or not _standard(mlp.gate_up_proj)
    ):
        return None
    w = mlp.gate_up_proj.weight
    if w is not state.source() or w.data_ptr() != state.address or _version(w) != state.version:
        return None
    y = _apply(state.program, x, state.weight)
    _LOGGER.info("HY4 DFly gate/up %s selected in Q5 graph", _TAG)
    return y
