# SPDX-License-Identifier: Apache-2.0
"""Optional Ascend 950 decode iHC. Device objects are loaded once per worker."""

import ctypes
import logging
import math
from functools import cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


class _Args(ctypes.Structure):
    _fields_ = (
        [
            (key, ctypes.c_uint64)
            for key in (
                "x",
                "old_residual",
                "previous_post",
                "projection",
                "scales",
                "bases",
                "norm",
                "identity",
                "new_residual",
                "new_post",
                "out",
                "out_scale",
                "partial",
                "squares",
            )
        ]
        + [("rows", ctypes.c_uint32), ("output_mode", ctypes.c_uint32)]
        + [(key, ctypes.c_float) for key in ("norm_eps", "hc_norm_eps", "gate_eps", "magnitude")]
    )


class _DualArgs(_Args):
    _fields_ = [("unquantized", ctypes.c_uint64)]


class _RmsArgs(_Args):
    _fields_ = [
        ("gamma0", ctypes.c_uint64),
        ("inverse0", ctypes.c_uint64),
        ("normalized0", ctypes.c_uint64),
        ("eps0", ctypes.c_float),
        ("diagnostics", ctypes.c_uint32),
    ]


def can_defer(attn):
    from vllm_ascend.ops.layernorm import AscendRMSNorm

    norm = getattr(attn, "post_proj_norm", None)
    if type(norm) is not AscendRMSNorm or getattr(attn, "sequence_parallel_output", True):
        return False
    if getattr(norm, "bias_loaded", False) or not getattr(norm, "has_weight", True):
        return False
    if any(getattr(m, k, None) for m in (attn, norm) for k in ("_forward_hooks", "_forward_pre_hooks")):
        return False
    if getattr(norm, "_forward_method", None) != getattr(norm, "forward_oot", None):
        return False
    weight = getattr(norm, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.shape == (3072,)
        and weight.is_contiguous()
        and weight.dtype == torch.bfloat16
        and weight.device.type == "npu"
        and weight.device.index == torch.npu.current_device()
        and math.isfinite(norm.variance_epsilon)
        and norm.variance_epsilon > 0
    )


def _supported(x, residual, post, params, identity, first, device):
    if not (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.ndim == 2
        and 1 <= x.shape[0] <= 12
        and x.shape[1] == 3072
        and isinstance(params, tuple)
        and len(params) == 4
        and x.device.index == device
        and torch.npu.current_device() == device
    ):
        return False
    n = x.shape[0]
    spec = [
        (x, (n, 3072), torch.bfloat16),
        (residual, (n, 4, 3072), torch.bfloat16),
        (post, (n, 4), torch.float32),
        (params[0], (24, 12288), torch.float32),
        (params[1], (3,), torch.float32),
        (params[2], (24,), torch.float32),
        (params[3], (3072,), torch.float32),
        (identity, (n, 4, 4), torch.float32),
    ]
    if first is not None:
        spec.append((first.weight, (3072,), torch.bfloat16))
    import torch_npu

    return all(
        isinstance(t, torch.Tensor)
        and t.device == x.device
        and t.shape == shape
        and t.dtype == dtype
        and t.is_contiguous()
        and t.data_ptr() % 32 == 0
        and torch_npu.get_npu_format(t) == 2
        for t, shape, dtype in spec
    )


_ENTRIES = {
    "v5": b"hyper_ihc_decode",
    "r9": b"hyper_ihc_rms0",
    "d12": b"hyper_ihc_dual",
    "p15": b"hyper_qa_kv",
    "a38": b"hyper_absorb",
    "x30": b"hyper_ihc_prefix",
    "t37": b"hyper_ihc_mean_tail",
    "i28": b"hyper_ihc28",
}


class _Kernel:
    def __init__(self, device, tag, path, digest):
        from hashlib import sha256

        if ctypes.sizeof(_Args) != 136 or ctypes.sizeof(_RmsArgs) != 168 or ctypes.sizeof(_DualArgs) != 144:
            raise RuntimeError("Unsupported iHC device argument layout")
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("iHC object changed during preparation")
        self.device = device
        self.tag = tag
        self.rms = tag == "r9"
        self.dual = tag == "d12"
        self.lib = ctypes.CDLL("libascendcl.so")
        ptr = ctypes.c_void_p
        self.lib.aclGetRecentErrMsg.restype = ctypes.c_char_p
        self.lib.aclrtBinaryLoadFromFile.argtypes = [ctypes.c_char_p, ptr, ctypes.POINTER(ptr)]
        self.lib.aclrtBinaryGetFunction.argtypes = [ptr, ctypes.c_char_p, ctypes.POINTER(ptr)]
        self.lib.aclrtLaunchKernelWithHostArgs.argtypes = [
            ptr,
            ctypes.c_uint32,
            ptr,
            ptr,
            ptr,
            ctypes.c_size_t,
            ptr,
            ctypes.c_size_t,
        ]
        self.handle, self.function = ptr(), ptr()
        self._check(self.lib.aclrtBinaryLoadFromFile(bytes(path), None, ctypes.byref(self.handle)))
        entry = _ENTRIES[tag]
        self._check(self.lib.aclrtBinaryGetFunction(self.handle, entry, ctypes.byref(self.function)))

    def _check(self, status):
        if status:
            raise RuntimeError(f"iHC launch status {status}, {self.lib.aclGetRecentErrMsg()}")

    def launch(self, blocks, args):
        self._check(
            self.lib.aclrtLaunchKernelWithHostArgs(
                self.function,
                blocks,
                torch.npu.current_stream().npu_stream,
                None,
                ctypes.byref(args),
                ctypes.sizeof(args),
                None,
                0,
            )
        )

    def __call__(self, x, residual, post, params, identity, pre, norm, *, first=None, share=False):
        if self.tag == "i28":
            return None  # Requires the extended capture-only ABI in fast28.py.
        if self.rms != (first is not None) or (self.rms and share) or (self.dual and not share):
            return None
        if not _supported(x, residual, post, params, identity, first, self.device):
            return None
        scalars = (norm.variance_epsilon, pre.layernorm_epsilon, pre.hc_eps, pre.magnitude)
        if pre.hc_mult != 4 or pre.magnitude != 2.0 or not all(math.isfinite(v) and v > 0 for v in scalars):
            return None
        n = x.shape[0]
        updated = torch.empty_like(residual)
        gate = torch.empty_like(post)
        y = torch.empty_like(x, dtype=torch.float8_e4m3fn if share else torch.bfloat16)
        scale = x.new_empty((n, 48, 2), dtype=torch.uint8) if share else None
        partial = x.new_empty((24, n, 16), dtype=torch.float32)
        squares = x.new_empty((24, 16), dtype=torch.float32)
        buffers = (x, residual, post, *params, identity, updated, gate, y, scale, partial, squares)
        addresses = tuple(t.data_ptr() if t is not None else 0 for t in buffers)
        if self.dual:
            unquantized = torch.empty_like(x)
            args = _DualArgs(*addresses, n, 1, *scalars, unquantized.data_ptr())
        elif first is None:
            args = _Args(*addresses, n, int(share), *scalars)
        else:
            inv = x.new_empty((n,), dtype=torch.float32)
            args = _RmsArgs(
                *addresses, n, 0, *scalars, first.weight.data_ptr(), inv.data_ptr(), 0, first.variance_epsilon, 0
            )
        # A submitted launch cannot safely be replayed via a fallback branch.
        self.launch(24, args)
        if share:
            from ..attention import PreparedLinearInput

            y = PreparedLinearInput(y, scale, torch.bfloat16)
            if self.dual:
                from ..attention import _IhcSparseInput

                y = _IhcSparseInput(unquantized, y)
        return y, gate, updated


@cache
def load(tag, device):
    """Only call from weight preparation, before capture. Keep binary handles alive."""
    from vllm_ascend.device.device_config import is_950

    if not is_950() or tag not in _ENTRIES:
        return None
    try:
        if (
            not torch.npu.is_available()
            or torch.npu.current_device() != device
            or torch.npu.is_current_stream_capturing()
            or "950" not in str(torch.npu.get_device_name(device))
        ):
            return None
        from .hyper_toolchain import checked_object

        artifact = checked_object(tag)
        if artifact is None:
            return None
        return _Kernel(device, tag, *artifact)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Using the original HY4 iHC boundary because %s is unavailable (%s).", tag, exc)
        return None
