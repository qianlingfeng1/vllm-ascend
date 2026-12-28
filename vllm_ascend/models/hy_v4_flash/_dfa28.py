# SPDX-License-Identifier: Apache-2.0
"""Optional five-query BF16 DFly Q-A, KV-A and gate projection for Ascend 9572."""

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

_TAG = "c32"
_K = 3072
_WIDTHS = (1024, 576, 8192)
_LOGGER = logging.getLogger(__name__)


class _Prepared(NamedTuple):
    sources: tuple
    weights: tuple[torch.Tensor, ...]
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


def _linears(attn):
    return attn.q_a_proj, attn.kv_a_proj_with_mqa, attn.linear_gate


def _standard(attn):
    return all(_plain(op, width) for op, width in zip(_linears(attn), _WIDTHS, strict=True))


def _direct_binding(linear, width):
    op = getattr(linear, "custom_op", None)
    if op is None:
        return True
    if width not in _WIDTHS[:2]:
        return False
    from vllm_ascend.ops.linear import AscendReplicatedLinear
    from vllm_ascend.ops.linear_op import CustomLinearOp, CustomReplicatedOp

    # Replicated TP1 Q-A/KV-A dispatch through this bias-free quant_method.apply wrapper.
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


def _plain(linear, width):
    from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear, UnquantizedLinearMethod

    from vllm_ascend.ops.linear import (
        AscendColumnParallelLinear,
        AscendReplicatedLinear,
        AscendUnquantizedLinearMethod,
    )

    module = torch.nn.modules.module
    if width == 8192:
        classes = (ColumnParallelLinear, AscendColumnParallelLinear)
    else:
        classes = (ReplicatedLinear, AscendReplicatedLinear)
    return (
        type(linear) in classes
        and type(linear.quant_method) in (UnquantizedLinearMethod, AscendUnquantizedLinearMethod)
        and getattr(linear, "tp_size", 1) == 1
        and linear.weight.dtype == torch.bfloat16
        and linear.weight.shape == (width, _K)
        and linear.weight.device.type == "npu"
        and linear.weight.is_contiguous()
        and _nd(linear.weight)
        and linear.bias is None
        and linear.return_bias
        and getattr(linear, "out_dtype", None) is None
        and _direct_binding(linear, width)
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
    binary = root / "attn.so"
    side = root / "attn.so.meta.json"
    for path in (record, binary, side):
        if not path.is_file() or path.resolve() != path:
            raise ValueError("Expected an absolute local kernel path without symlinks")
    if sha256(record.read_bytes()).hexdigest() != "e371582ef492b7d00fa7e284ec1fbb8540a2513852eafb53ff4dc52c77a800a2":
        raise ValueError("Unrecognized DFly build manifest")
    info = json.loads(record.read_bytes())
    if (
        info["tag"] != _TAG
        or str(dsl.__version__) != info["version"]
        or info["kernel"] != "52e8ab9a4ad9c5192d1e8fc7292c4196cadc298c67a99c0bb878aef585dabe5b"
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
    return _program(os.getpid(), device, os.environ["HY4_DFA28_DIR"])


def _pack(ws):
    w = torch.cat(ws, dim=0)
    # GM panels for this specialization, in reduction order within each column tile.
    logical = w.reshape(306, 32, 3, 64, 16).permute(2, 0, 3, 1, 4)
    dense = logical.contiguous()
    packed = torch.empty((918, 32768), device=w.device, dtype=w.dtype)
    packed.copy_(dense.view(packed.shape))
    if not _nd(packed):
        raise ValueError("DFly projection needs a contiguous ND storage descriptor")
    restored = packed.view(logical.shape).permute(1, 3, 0, 2, 4).reshape(w.shape)
    if not torch.equal(restored.view(torch.uint8), w.view(torch.uint8)):
        raise ValueError("DFly attention input layout failed byte comparison")
    return (packed,)


def _apply(program, x, weights):
    outputs = tuple(torch.empty((5, c), device=x.device, dtype=x.dtype) for c in _WIDTHS)
    program(x, weights[0], *outputs)
    return outputs


def _prepare(attn):
    ops = _linears(attn)
    ws = tuple(op.weight for op in ops)
    device = ws[0].device
    if any(w.device != device for w in ws):
        raise ValueError("Mismatched DFly input devices")
    program = _load(device)
    packed = _pack(tuple(w.detach() for w in ws))
    x = torch.arange(5 * _K, device="cpu", dtype=torch.float32).remainder_(113).sub_(56).view(5, _K)
    x = x.to(device=device, dtype=ws[0].dtype)
    actual = _apply(program, x, packed)
    for op, y in zip(ops, actual, strict=True):
        ref, bias = op(x)
        if (
            bias is not None
            or ref.shape != y.shape
            or ref.dtype != y.dtype
            or not y.is_contiguous()
            or not torch.equal(ref.view(torch.uint8), y.view(torch.uint8))
        ):
            raise ValueError("DFly Q-A, KV-A and gate failed byte comparison at load")
    sources = tuple((weakref.ref(w), w.data_ptr(), _version(w)) for w in ws)
    return _Prepared(sources, packed, program)


@torch.no_grad()
def install(draft):
    """Publish only a complete set. Reload keeps captured addresses unchanged."""
    layers = [layer.self_attn for layer in draft.layers]
    previous = [getattr(attn, "_hy4_dfa28", None) for attn in layers]
    reload = any(old is not None for old in previous)
    if not reload and os.getenv("HY4_DFA28") != _TAG:
        return
    try:
        if len(layers) != 5:
            raise ValueError(f"Expected five DFly layers, got {len(layers)}")
        for index, attn in enumerate(layers):
            for op, width in zip(_linears(attn), _WIDTHS, strict=True):
                if not _plain(op, width):
                    wrapper = getattr(op, "custom_op", None)
                    raise ValueError(
                        f"Unexpected DFly layer={index} width={width} op={type(op).__name__} "
                        f"binding={type(wrapper).__name__} method={type(op.quant_method).__name__} "
                        f"weight={op.weight.shape} format={torch_npu.get_npu_format(op.weight)}"
                    )
            if not _target(attn.q_a_proj.weight.device):
                raise ValueError(f"Unexpected hardware or stream quota on DFly layer {index}")
        if torch.npu.is_current_stream_capturing():
            raise ValueError("Cannot install DFly projections during capture")
        prepared = [_prepare(attn) for attn in layers]
        if reload:
            for old, new in zip(previous, prepared, strict=True):
                if (
                    old is None
                    or len(old.weights) != len(new.weights)
                    or any(
                        a.shape != b.shape or a.device != b.device
                        for a, b in zip(old.weights, new.weights, strict=True)
                    )
                    or old.program is not new.program
                ):
                    raise ValueError("Incompatible DFly Q-A, KV-A and gate reload")
            for i, (old, new) in enumerate(zip(previous, prepared, strict=True)):
                for a, b in zip(old.weights, new.weights, strict=True):
                    a.copy_(b)
                prepared[i] = new._replace(weights=old.weights)
    except (ValueError, TypeError, ImportError, KeyError, OSError, AttributeError, RuntimeError) as exc:
        if reload:
            raise RuntimeError("Cannot refresh a captured DFly projection") from exc
        _LOGGER.warning("Keeping original DFly Q-A, KV-A and gate projection (%s)", exc)
        return
    for attn, state in zip(layers, prepared, strict=True):
        attn._hy4_dfa28 = state
    _LOGGER.info("HY4 DFly Q-A, KV-A and gate %s ready, 5 layers, BF16 load check passed", _TAG)


def project(attn, x, state):
    """Return None for any input outside the exact verified graph contract."""
    if (
        type(x) is not torch.Tensor
        or x.shape != (5, _K)
        or x.dtype != torch.bfloat16
        or x.device != state.weights[0].device
        or not x.is_contiguous()
        or x.storage_offset() != 0
        or torch.is_grad_enabled()
        or not _target(x.device)
        or not torch.npu.is_current_stream_capturing()
        or not _nd(x)
        or not _standard(attn)
    ):
        return None
    for op, (ref, addr, version) in zip(_linears(attn), state.sources, strict=True):
        w = op.weight
        if w is not ref() or w.data_ptr() != addr or _version(w) != version:
            return None
    y = _apply(state.program, x, state.weights)
    _LOGGER.info("HY4 DFly Q-A, KV-A and gate %s selected in Q5 graph", _TAG)
    return y
