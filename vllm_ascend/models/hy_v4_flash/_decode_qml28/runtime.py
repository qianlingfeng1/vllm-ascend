# SPDX-License-Identifier: Apache-2.0
"""Optional offline-built, byte-pinned small window QML. No runtime compiler."""
import atexit
import torch
from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import struct


LOGGER = logging.getLogger(__name__)
KERNEL = "92fa69e7e0fec0231ffa8946100969874ccf799741b2e26380ba9e1eed04996d"
SPECIALIZED_SOURCE = "aece98ed47f61d8c79c5571271a1768df15ef9f6e725da155d7bbeae0be10ebd"


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def device_digest(blob):
    """Host build IDs may differ. The whole executable device payload must match."""
    if (len(blob) < 64 or not blob.startswith(b"\x7fELF\x02\x01") or
            struct.unpack_from("<H", blob, 18)[0] != 183):
        raise ValueError("Expected an AArch64 little-endian ELF shared object")
    table, = struct.unpack_from("<Q", blob, 40)
    stride, count, names_index = struct.unpack_from("<HHH", blob, 58)
    if not 0 < names_index < count or stride != 64 or table + stride * count > len(blob):
        raise ValueError("Invalid CANN module table")

    def section(i):
        base = table + stride * i
        name, kind = struct.unpack_from("<II", blob, base)
        offset, length = struct.unpack_from("<QQ", blob, base + 24)
        if kind == 8:
            return name, None
        if offset + length > len(blob):
            raise ValueError("Invalid device section bounds")
        return name, memoryview(blob)[offset:offset + length]

    names = bytes(section(names_index)[1])
    hits = []
    for i in range(count):
        name, payload = section(i)
        if names[name:].split(b"\x00", 1)[0] == b".aicore_binary":
            if not payload:
                raise ValueError("Empty device code")
            hits.append(sha256(payload).hexdigest())
    if len(hits) != 1:
        raise ValueError("Expected a single CANN device image")
    return hits[0]


def verify(folder):
    lib = folder / "window.so"
    side = folder / "window.so.meta.json"
    record = folder / "build.json"
    for path in (lib, side, record):
        if not path.is_file() or path.resolve() != path:
            raise ValueError("Unrecognized local build path")
    data = json.loads(record.read_text("utf-8"))
    if not (data["kernel"] == KERNEL and data["source"] == SPECIALIZED_SOURCE
            and fingerprint(lib) == data["host"] and fingerprint(side) == data["metadata"]
            and device_digest(lib.read_bytes()) == KERNEL):
        raise ValueError("Unrecognized local QML build")
    return lib


@lru_cache(maxsize=None)
def _resolve(device_index, pid):
    # Keep the binding alive independently for each worker and each NPU.
    # A graph retains the executable even when its original layer is gone.
    folder = Path(os.environ.get("HY4_QML28_DIR", ""))
    if not folder.is_absolute() or folder.resolve() != folder:
        return None
    if not (folder / "build.json").is_file():
        return None
    program = None
    try:
        from .host import bind, vendor

        import torch

        installed = vendor()
        binary = verify(folder)
        if pid != os.getpid() or torch.npu.current_device() != device_index:
            return None
        torch.npu.set_device(device_index)
        program = installed.dsl.load(str(binary))
        result = bind(installed, program)
    except (TypeError, ValueError, AttributeError, RuntimeError, ImportError, KeyError, OSError, struct.error) as exc:
        if program is not None:
            program.close()
        LOGGER.warning("Keeping CANN QML because the optional local program is unavailable (%s)", exc)
        return None
    LOGGER.info("HY4 SWA QML28 ready on device %d, kernel %s", device_index, KERNEL)
    atexit.register(program.close)
    return result


def prepare(device):
    import torch

    if not os.environ.get("HY4_QML28_DIR"):
        return None
    if not torch.npu.is_available() or torch.npu.is_current_stream_capturing():
        return None
    if device.type != "npu" or device.index != torch.npu.current_device():
        return None
    if not full_quota(device):
        return None
    if "950" not in str(torch.npu.get_device_name(device.index)):
        return None
    if os.environ.get("CANNBOTDSL_NPU_ARCH", "dav-3510") != "dav-3510":
        return None
    return _resolve(device.index, os.getpid())


def full_quota(device):
    """Check the physical device and current stream before using the 28-Cube schedule."""
    try:
        npu = torch.npu
        props = npu.get_device_properties(device)
        limits = npu.get_stream_limit(npu.current_stream(device))
        cube, vector = limits["cube_core_num"], limits["vector_core_num"]
        return (type(cube) is int and type(vector) is int
                and props.cube_core_num == 28 and props.vector_core_num >= 56 and cube >= 28 and vector >= 56)
    except (TypeError, AttributeError, KeyError, RuntimeError, ValueError):
        return False


def supported(layer, state, x, sx):
    if not (
        layer.use_pd_decode and layer.is_window_layer and layer.indexer is None and not layer.sequence_parallel_output
        and (layer.local_heads, layer.nope_dim, layer.latent_dim, layer.rope_dim) == (64, 192, 512, 64)
        and x.device.type == "npu" and x.device.index == torch.npu.current_device()
        and x.ndim == 2 and x.shape[1] == 3072 and x.shape[0] == 6
        and x.dtype == torch.float8_e4m3fn and x.is_contiguous()
        and sx.shape in ((x.shape[0], 48, 2), (x.shape[0], 96)) and sx.dtype in (torch.uint8, torch.float8_e8m0fnu) and sx.is_contiguous()
        and torch.npu.is_current_stream_capturing() and len(state["weights"]) == len(state["scales"]) == 3
    ):
        return False
    if not full_quota(x.device):
        return False
    import torch_npu

    layouts = ((3072, 1024), (1024, 16384), (3072, 576))
    for (k, n), w, s in zip(layouts, state["weights"], state["scales"]):
        if (w.shape != (k, n) or s.shape != (k // 64, n, 2) or w.dtype != torch.float8_e4m3fn
                or s.dtype != torch.float8_e8m0fnu or w.device != x.device or s.device != x.device
                or torch_npu.get_npu_format(w) != 29 or torch_npu.get_npu_format(s) != 29):
            return False
    return (
        state["gamma"].shape == (1024,) and state["gamma_k"].shape == (512,)
        and state["gamma"].dtype == state["gamma_k"].dtype == torch.float32
        and state["cache"].ndim == 4 and state["cache"].shape[1:] == (128, 1, 576)
        and state["cache"].dtype == torch.bfloat16 and state["cache"].shape[0] >= 1
        and state["slots"].dtype == torch.int64 and state["slots"].numel() >= x.shape[0]
        and layer._decode_key_projection.shape == (64, 192, 512)
        and layer._decode_key_projection.dtype == torch.bfloat16
        and all(t.device == x.device and t.is_contiguous() for t in
                (sx, state["gamma"], state["gamma_k"], state["cache"], state["slots"], layer._decode_key_projection))
    )


def run(mod, args, eps, return_qr=False):
    return mod.quant_mla_prolog_native(
        *args, mod.WQrQuantMode.A8W8_MXFP8, mod.QkvQuantMode.A16C16,
        rope_mode=mod.RopeMode(0), return_qr=return_qr, norm_eps=eps,
    )
