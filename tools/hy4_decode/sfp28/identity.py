# SPDX-License-Identifier: Apache-2.0
import struct
from hashlib import sha256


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
