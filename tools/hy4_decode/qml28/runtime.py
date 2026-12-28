# SPDX-License-Identifier: Apache-2.0
"""Optional offline-built, byte-pinned small window QML. No runtime compiler."""
import atexit
from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import struct


LOGGER = logging.getLogger(__name__)
KERNEL = "device_section_sha256"
SPECIALIZED_SOURCE = "specialized_source_sha256"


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
    folder = Path(__file__).resolve().parent / "a5"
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
    atexit.register(program.close)
    return result


def prepare(device):
    import torch

    if not torch.npu.is_available() or torch.npu.is_current_stream_capturing():
        return None
    if device.type != "npu" or device.index != torch.npu.current_device():
        return None
    if "950" not in str(torch.npu.get_device_name(device.index)):
        return None
    if os.environ.get("CANNBOTDSL_NPU_ARCH", "dav-3510") != "dav-3510":
        return None
    return _resolve(device.index, os.getpid())
