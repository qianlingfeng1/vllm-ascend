# SPDX-License-Identifier: Apache-2.0
"""Opt-in 28-Cube HY4 W4A8 down projection. Native weights always remain available."""

import logging
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import torch
import torch_npu

from . import _gmm2_layout
from ._decode_route_pair.guards import decode_batch, separate

log = logging.getLogger(__name__)

_NAME = "t64f"
_WIDTH = 64
_ABI = "031e566f8308f28935e7f15caa9b2dd0006d0608e25ad1edcb90a2aab29292a2"
_HASH = "d58ae4821274cfe1e36551586f32b29856b53a5a6f5f9300dd377b3db5051174"
_META = "9ba551ed564d91ad11a3d8d35c947dc2e15bbdc77cd003df9b5b92ad7ace3b75"
_CANN_INFO = Path("/usr/local/Ascend/cann/aarch64-linux/ascend_toolkit_install.info")


@dataclass
class _State:
    program: object
    panels: tuple
    pointers: tuple = ()


def configure(method, gate, config, vllm):
    """Only a regular TP1 DP4 EP consumer with 16 distinct choices per token."""
    root = os.environ.get("HY4_GMM2_DIR")
    if not root:
        return
    pc = vllm.parallel_config
    if (
        not Path(root).is_absolute()
        or getattr(config, "num_experts", None) != 512
        or getattr(config, "num_experts_per_tok", None) != 16
        or getattr(config, "moe_intermediate_size", None) != 1536
        or getattr(vllm.kv_transfer_config, "kv_role", None) != "kv_consumer"
        or getattr(pc, "data_parallel_size", None) != 4
        or getattr(pc, "tensor_parallel_size", None) != 1
        or getattr(pc, "pipeline_parallel_size", None) != 1
        or not getattr(pc, "enable_expert_parallel", False)
        or getattr(pc, "enable_eplb", False)
        or getattr(vllm.model_config, "enable_sleep_mode", False)
        or vllm.lora_config is not None
        or method.group_size != 32
        or method.use_expert_weight_list
        or not method.prefer_mc2_counts
    ):
        log.warning("HY4 GMM2 native config %s", gate.prefix)
        return
    method._down28 = (ref(gate), root)


@lru_cache(maxsize=1)
def _load(root):
    import cannbotdsl as dsl

    if (
        sys.version_info[:2] != (3, 12)
        or str(torch.__version__) != "2.13.0+cpu"
        or str(torch_npu.__version__) != "2.13.0.post1+dev20261216"
        or str(dsl.__version__) != "0.8.4"
        or os.environ.get("CANNBOTDSL_NPU_ARCH", "dav-3510") != "dav-3510"
        or "version=9.3.0.P253" not in _CANN_INFO.read_text().splitlines()
    ):
        raise ValueError("unverified runtime")
    path = Path(root) / (_NAME + ".so")
    for item, expected in ((path, _HASH), (path.with_suffix(".so.meta.json"), _META)):
        if (
            not item.is_absolute()
            or item.resolve() != item
            or sha256(item.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"unverified GMM2 artifact {item}")
    p = dsl.load(str(path))
    if p.contract_digest != _ABI:
        p.close()
        raise ValueError("invalid down ABI")
    return p


def _supported(device):
    if device.type != "npu" or str(torch.npu.get_device_name(device.index)) != "Ascend950DT_9572":
        return False
    prop = torch.npu.get_device_properties(device.index)
    return prop.cube_core_num == 28 and prop.vector_core_num == 56


def prepare(method, layer):
    """Pack each checkpoint once, immediately before the native NZ transform."""
    gate, root = method._down28
    if gate() is None:
        return None
    prefix = gate().prefix
    try:
        w, s = layer.w2_weight, layer.w2_weight_scale
        if (
            method.use_expert_weight_list
            or getattr(getattr(layer, "moe_config", None), "deepgemm_mega_moe", False)
            or not _supported(w.device)
            or torch.npu.is_current_stream_capturing()
            or torch.npu.mem_get_info(w.device.index)[0] < (3 << 30)
        ):
            log.warning("HY4 GMM2 native device or capacity %s", prefix)
            return None
        p = _load(root)
    except (ImportError, RuntimeError, OSError, AttributeError, TypeError, ValueError, KeyError) as exc:
        log.warning("HY4 GMM2 native loader %s %s", prefix, exc)
        return None
    try:
        panels = _gmm2_layout.pack(w, s, _WIDTH)
    except (ValueError, torch.OutOfMemoryError) as exc:
        log.warning("HY4 GMM2 native layout %s %s", prefix, exc)
        return None
    return _State(p, panels)


def _pointers(method, layer, device):
    if method.use_expert_weight_list or not getattr(layer, "_mxfp4_transformed", False):
        return ()
    w, s = getattr(layer, "w2_weight", None), getattr(layer, "w2_weight_scale", None)
    if (
        w is None
        or s is None
        or w.device != device
        or s.device != device
        or w.shape != (128, 768, 1536)
        or s.shape != (128, 24, 1536, 2)
        or w.dtype != torch.uint8
        or s.dtype != torch.uint8
    ):
        return ()
    return w.data_ptr(), s.data_ptr()


def _valid(x, s, counts, panels):
    w, sw, lut = panels
    dev = w.device
    return (
        all(
            type(t) is torch.Tensor
            and t.device == dev
            and t.is_contiguous()
            and t.storage_offset() == 0
            and t.data_ptr()
            and not t.data_ptr() % 32
            for t in (x, s, counts, w, sw, lut)
        )
        and x.shape == (384, 1536)
        and x.dtype == torch.float8_e4m3fn
        and s.shape == (384, 24, 2)
        and s.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and counts.shape == (128,)
        and counts.dtype == torch.int64
        and w.shape == (128 * 3072 // _WIDTH, 384 * _WIDTH)
        and w.dtype == torch.uint8
        and sw.shape == (12288, 24, 16, 2)
        and sw.dtype == torch.uint8
        and lut.shape == (512,)
        and lut.dtype == torch.uint8
        and separate(x, s, counts, w, sw, lut)
    )


def _run(state, x, s, counts):
    w, sw, lut = state.panels
    y = x.new_empty((384, 1536), dtype=torch.bfloat16)
    # Only rows selected by MC2 counts are consumed by combine, as in grouped_matmul.
    state.program(x, w, s.view(torch.float8_e8m0fnu), sw, lut, counts, y)
    return y


@torch.no_grad()
def verify(method, layer, state, native):
    """One byte check per shard covering every expert, outside graph capture."""
    prefix = method._down28[0]().prefix
    dev = state.panels[0].device
    state.pointers = _pointers(method, layer, dev)
    if not state.pointers:
        log.warning(
            "HY4 GMM2 native transform %s weight=%s scale=%s",
            prefix,
            getattr(getattr(layer, "w2_weight", None), "dtype", None),
            getattr(getattr(layer, "w2_weight_scale", None), "dtype", None),
        )
        return None
    # No RNG consumption and no references to temporary verification buffers survive.
    bits = torch.arange(384 * 1536, dtype=torch.int32, device="cpu").reshape(384, 1536)
    x = (((bits * 31 + 43) % 1009 - 504).float() / 256).bfloat16().to(dev)
    q, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=0)
    if s.shape == (384, 48):
        s = s.reshape(384, 24, 2)
    counts = torch.full((128,), 3, dtype=torch.int64, device=dev)
    if not _valid(q, s, counts, state.panels):
        log.warning("HY4 GMM2 native preflight ABI %s", prefix)
        return None
    inputs = SimpleNamespace(layer=layer, group_list=counts, group_list_type=1, hidden_states=x)
    expected = native(inputs, q, s)
    actual = _run(state, q, s, counts)
    if not torch.equal(expected.view(torch.uint8).cpu(), actual.view(torch.uint8).cpu()):
        log.warning("HY4 GMM2 native byte mismatch %s", prefix)
        return None
    log.warning("HY4 GMM2 prepared %s %s", _NAME, prefix)
    return state


def try_decode(method, inputs, x, s, metadata):
    state = getattr(inputs.layer, "_down28_state", None)
    if state is None or torch.compiler.is_compiling() or torch.is_grad_enabled():
        return None
    gate = method._down28[0]()
    if gate is None or not torch.npu.is_current_stream_capturing():
        return None
    # Admitted graph has 4 ranks x 6 tokens. Every token picks distinct experts.
    # Hence per-expert <= 24, sum <= 4*6*16. No host read of device counts.
    if not decode_batch(metadata(gate.metadata_layer_name)):
        return None
    if (
        inputs.group_list_type != 1
        or inputs.hidden_states.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or getattr(inputs, "lora_context", None) is not None
        or not method.prefer_mc2_counts
        or torch.npu.matmul.cube_math_type != torch.npu.CubeMathType.KEEP_DTYPE
        or _pointers(method, inputs.layer, state.panels[0].device) != state.pointers
        or not _valid(x, s, inputs.group_list, state.panels)
    ):
        log.warning(
            "HY4 GMM2 native capture %s group_type=%s arguments=%s",
            gate.prefix,
            inputs.group_list_type,
            [
                (tuple(a.shape), str(a.dtype), a.storage_offset(), a.is_contiguous())
                if isinstance(a, torch.Tensor)
                else type(a).__name__
                for a in (x, s, inputs.group_list)
            ],
        )
        return None
    y = _run(state, x, s, inputs.group_list)
    log.warning("HY4 GMM2 captured %s %s", _NAME, gate.prefix)
    return y
