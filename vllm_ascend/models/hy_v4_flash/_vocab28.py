# SPDX-License-Identifier: Apache-2.0
"""One shared BF16 projection pack for full-K target and DFly vocabulary GEMMs."""

import logging
import weakref
from typing import NamedTuple

import torch
import torch_npu

_LOG = logging.getLogger(__name__)
_VOCAB = 120832
_HIDDEN = 3072


class Pack(NamedTuple):
    source: weakref.ReferenceType
    address: int
    version: int | None
    columns: tuple[torch.Tensor, ...]


def full_quota(device):
    try:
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


def _format(t, code):
    value = torch_npu.get_npu_format(t)
    return value == code or str(value).split(".")[-1] in (
        ("ND", "FORMAT_ND") if code == 2 else ("FRACTAL_NZ", "FORMAT_FRACTAL_NZ")
    )


def _version(t):
    return None if t.is_inference() else t._version


def packed_columns(w, layout):
    """Slice only output columns. The K=3072 reduction is never partitioned."""
    widths = {
        "nz": (_VOCAB,),
        "pad": (_VOCAB,),
        "whole": (_VOCAB,),
        "pair": (28 * 2176, _VOCAB - 28 * 2176),
        "four": (28 * 1024,) * 3 + (_VOCAB - 3 * 28 * 1024,),
        "pair256": (28 * 2048, _VOCAB - 28 * 2048),
    }[layout]
    bank = []
    for rows in w.detach().split(widths, dim=0):
        normal = rows if layout in ("nz", "pad") else rows.t().contiguous()
        if layout == "pad":
            # 28 AIC x 17 panels of 256 columns, no tail. Fill from a strided
            # source into one temporary to avoid holding two full transposes.
            normal = w.new_zeros((_HIDDEN, 28 * 17 * 256))
            for start in range(0, _HIDDEN, 32):
                normal[start : start + 32, :_VOCAB].copy_(rows.t()[start : start + 32].contiguous())
        packed = torch_npu.npu_format_cast(normal, 29)
        if not _format(packed, 29) or packed.shape != normal.shape:
            raise ValueError("Unrecognized vocabulary layout")
        del normal
        check = torch_npu.npu_format_cast(packed, 2)
        # Compare bytewise in bounded groups, including signed zero and nonfinite bit patterns.
        native = rows if layout == "nz" else rows.t()
        step = 1024 if layout == "nz" else 32
        for start in range(0, native.shape[0], step):
            expected = native[start : start + step].contiguous()
            restored = check[start : start + step, : native.shape[1]].contiguous()
            if not torch.equal(expected.view(torch.uint8), restored.view(torch.uint8)):
                raise ValueError("The BF16 vocabulary layout did not round-trip")
        del check, expected, restored
        bank.append(packed.t() if layout == "nz" else packed)
    return tuple(bank)


def install(head, layout):
    """Call after loading all weights, before graph capture and only for an unmodified local head."""
    w = head.weight
    previous = getattr(head, "_hy4_vocab28", None)
    if (
        head.tp_size != 1
        or w.device.type != "npu"
        or w.dtype != torch.bfloat16
        or w.shape != (_VOCAB, _HIDDEN)
        or not w.is_contiguous()
        or not _format(w, 2)
        or torch.npu.is_current_stream_capturing()
        or not full_quota(w.device)
    ):
        if previous is not None:
            raise RuntimeError("The installed vocabulary no longer matches the captured projection")
        return False
    try:
        columns = packed_columns(w, layout)
    except (RuntimeError, TypeError, ValueError) as exc:
        if previous is not None:
            raise
        _LOG.warning("Keeping original vocabulary projection (%s)", exc)
        return False
    if previous is not None:
        if [x.shape for x in previous.columns] != [x.shape for x in columns]:
            raise RuntimeError("Cannot change a captured vocabulary layout during weight reload")
        for dst, src in zip(previous.columns, columns, strict=True):
            dst.copy_(src)
        columns = previous.columns
    head._hy4_vocab28 = Pack(weakref.ref(w), w.data_ptr(), _version(w), columns)
    _LOG.info("HY4 9572 vocabulary pack ready, %s, %d columns", layout, sum(m.shape[1] for m in columns))
    return True


def multiply(x, bank, use_fp32):
    def project(weight):
        if use_fp32:
            return torch.mm(x, weight, out_dtype=torch.float32)
        return torch.nn.functional.linear(x, weight.t())

    if len(bank) == 1:
        result = project(bank[0])
        return result if result.shape[1] == _VOCAB else result[:, :_VOCAB].contiguous()
    return torch.cat([project(weight) for weight in bank], dim=1)


def dispatch(head, x, head_dtype, allow_target=True, allow_draft=True):
    pack = getattr(head, "_hy4_vocab28", None)
    if pack is None or x.ndim != 2 or x.shape[1] != _HIDDEN:
        return None
    target = allow_target and head_dtype == torch.float32 and x.shape[0] == 6
    draft = allow_draft and head_dtype is None and x.shape[0] == 5
    if not target and not draft:
        return None
    w = head.weight
    if (
        head.tp_size != 1
        or x.device.type != "npu"
        or x.device != w.device
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not _format(x, 2)
        or w is not pack.source()
        or w.data_ptr() != pack.address
        or _version(w) != pack.version
        or not full_quota(x.device)
    ):
        return None
    return multiply(x, pack.columns, target)
