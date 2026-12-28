# SPDX-License-Identifier: Apache-2.0
"""Verify the exact device image and launch contract of a local offline build."""

import json
import os
import struct
import sys
from hashlib import sha256
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
MODE = "vo28"
EXPECTED = {
    True: "56c04005f39dc886a8824d06444c6a497019bc44efb964aa27d1ca89e5d1e9dc",
    False: "2ddec31fc93bd9e32ec53dbc657c0aac96a67703d553f5c2339da93b8a5e580e",
}
CONTRACT = {
    True: "f80dd02754f941bcbc3929597b00b6aaa362b7fac23169e5b399ca66f6688311",
    False: "1850d43ba076d1564bf5193eb77e160cc02f18f393ce1e3362af86dfcf45c2cd",
}


def folder(masked):
    return DIRECTORY / "a5" / ("window" if masked else "sparse")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def device_digest(blob):
    """Host build IDs may differ. The whole executable device payload must match."""
    if len(blob) < 64 or not blob.startswith(b"\x7fELF\x02\x01") or struct.unpack_from("<H", blob, 18)[0] != 183:
        raise ValueError("Expected an AArch64 little-endian ELF shared object")
    (table,) = struct.unpack_from("<Q", blob, 40)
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
        return name, memoryview(blob)[offset : offset + length]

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


def metadata(root, masked):
    import cannbotdsl
    import torch
    import torch_npu

    if os.environ.get("CANNBOTDSL_NPU_ARCH", "dav-3510") != "dav-3510":
        raise ValueError("Unsupported CANN architecture")
    binary = root / "program.so"
    side = root / "program.so.meta.json"
    for path in (binary, side):
        if not path.is_file() or path.resolve() != path:
            raise ValueError("Expected a regular local program file")
    device = device_digest(binary.read_bytes())
    if device != EXPECTED[masked]:
        raise ValueError(f"Unverified {MODE} device image {device} for {root.name}")
    return {
        "mode": MODE,
        "masked": masked,
        "device": device,
        "host": fingerprint(binary),
        "metadata": fingerprint(side),
        "contract": CONTRACT[masked],
        "source": fingerprint(DIRECTORY / "value_kernel.py"),
        "compiler": str(getattr(cannbotdsl, "__version__", None)),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "python": list(sys.version_info[:3]),
    }


def load(root, masked):
    import cannbotdsl

    manifest = root / "program.json"
    if manifest.resolve() != manifest or json.loads(manifest.read_bytes()) != metadata(root, masked):
        raise ValueError("Local value program build changed")
    result = cannbotdsl.load(str(root / "program.so"))
    if result.contract_digest != CONTRACT[masked] or result.symbol_name != "run_" + CONTRACT[masked][:32]:
        result.close()
        raise ValueError("Incompatible value program launch contract")
    return result
