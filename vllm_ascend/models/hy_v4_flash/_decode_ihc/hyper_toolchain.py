# SPDX-License-Identifier: Apache-2.0
"""Optional offline compiler for the Ascend 950 HY4 decode kernels.

Run this file with python3 after installing the matching CANN development
toolchain. Runtime import never launches a compiler. Only objects with the
validated device code, constants, and ABI metadata are installed.
"""

import argparse
import json
import platform
import re
import shutil
import struct
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

# Initial full binaries are pinned separately from reproducible ELF sections.
# Bisheng can embed build-local symbol names, affecting .symtab and .strtab.
VARIANTS = {
    "v5": (
        "6dd110cc2267bb26fe28ed16c257cb57bed0bc6dc90411c9420023b708c5d8ce",
        "ffd645f0e324f18c9727ef33edf8e439c4d71b4b77bfb81f4dd4fb2864283164",
        (),
    ),
    "d12": (
        "bbc230b0a4149710d3d6b47e09189e82fde04ae866a42b51f4d2926e33b3036d",
        "1f944c2ecd0c67548afc2dba1235f004210e0910c1438fc87f80384870d729db",
        ("-DHYPER_DUAL=1",),
    ),
    "r9": (
        "d79750a32c5c375c05cb5f2ae7f072708593a22549e87c3b4aad06c05084c99d",
        "8023bd16d7ac236d5ca6a08dd83b36f8660ffa0adb87b8d84b71c4a9ed455e74",
        ("-DHYPER_RMS0=2",),
    ),
    "x30": (
        "5e8e46dffabb4ffb77204a5b64f0aba24e29544c4be7773a1dc894bee4c66a69",
        "f23f6d5956d7d378bc240d1b52a70d7dbdd4281252354a2a3b632355b7cf6fcc",
        ("-DHYPER_PREFIX_MODE=0", "-DHYPER_PREFIX_SPLIT=4"),
    ),
    "t37": (
        "10a72604533f5debe3ac7375926528d487bcf84ec74a00f3683c9faa8200a1f8",
        "7bcf3c367bad147553b64d22851723125cca545379aa3cd9c78ad738a7d968b1",
        ("-DHYPER_ADD_ORDER=2", "-DHYPER_TAIL_MEAN=1"),
    ),
    "p15": (
        "3e4919f5c7cce45129861b1373c96700f4f3255d4ae403ead8d12b433f2943fb",
        "9a9d8d63f0f26822eb1089954b633d3cde63a014bfd06340a3ee22c956fe599e",
        ("-DHYPER_QUERY_FOLD=512", "-DHYPER_QUERY_KV=256"),
    ),
    "a38": (
        "8be5ae7bc42a53e1364b44086afb03fd8bc464644dbfa4c535156b1d1354c2c1",
        "097ccd2bfdebb9299b82757ce7ce097c042b190613d0492b791f69607c41ea6f",
        ("-DHYPER_ABS_PARTS=1", "-DHYPER_ABS_TILE=64", "-DHYPER_ABS_DN=1"),
    ),
}
REBUILT_V5 = "e80ce959cde6328a6c964517f4b2e9dd90af3d3e6e82c52d148d2344ce4977a2"
VARIANTS = {k: VARIANTS[k] for k in ["v5", "x30", "t37"]}
BASE = Path(__file__).resolve().parent


VARIANTS["i28"] = ("61692722b26f38c97799195610564bd668bfdd3514ae690de1e760d9e0f58a08", "e011032d1cc0b49949e31981458439a09386527b8640f24023df4ae5a7735172", ('-DHYPER_FIXED_ROWS=6', '-DHYPER_RMS0=2', '-DHYPER_RMS_REUSE=2', '-DHYPER_PACK=1'))


def sections_digest(binary):
    if len(binary) < 64 or not binary.startswith(b"\x7fELF\x02\x01"):
        raise ValueError("Expected a little-endian ELF64 device binary")
    (table,) = struct.unpack_from("<Q", binary, 40)
    size, count, names_idx = struct.unpack_from("<HHH", binary, 58)
    if size != 64 or count < 2 or table + size * count > len(binary) or not 0 < names_idx < count:
        raise ValueError("Invalid ELF section table")
    rows = [struct.unpack_from("<IIQQQQIIQQ", binary, table + i * size) for i in range(count)]
    offset, length = rows[names_idx][4:6]
    names = binary[offset : offset + length]
    result = {}
    for pos, kind, flags, address, start, length, *_ in rows[1:]:
        if kind == 8 or length == 0:
            continue
        if start + length > len(binary) or pos >= len(names):
            raise ValueError("Invalid device section")
        name = names[pos:].split(b"\0", 1)[0].decode("ascii")
        if name in (".symtab", ".strtab"):
            if flags & 6:
                raise ValueError("Unexpected executable symbol table")
            continue
        if name in result:
            raise ValueError("Duplicated ELF section")
        result[name] = length, sha256(binary[start : start + length]).hexdigest()
    return sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify(tag, binary):
    original, stable, _ = VARIANTS[tag]
    checksum = sha256(binary).hexdigest()
    if checksum != original:
        if sections_digest(binary) != stable:
            raise ValueError(f"{tag} device instructions or ABI differ from the validated build")
        if tag != "v5" or checksum != REBUILT_V5:
            raise ValueError(f"{tag} full binary differs from the reproducible CANN build")
    return checksum


def checked_object(tag, directory=BASE):
    if tag not in VARIANTS:
        raise ValueError("Unsupported HY4 kernel")
    folder = Path(directory).resolve(strict=True)
    obj = folder / (tag + ".o")
    if not obj.is_file() or obj.is_symlink():
        return None
    digest = verify(tag, obj.read_bytes())
    if digest != VARIANTS[tag][0]:
        sidecar = folder / (tag + ".sha256")
        if not sidecar.is_file() or sidecar.is_symlink() or sidecar.read_text("ascii").strip() != digest:
            raise ValueError("Unexpected full-object digest")
    return obj, digest


def toolkit(root=None):
    if root is None:
        path = shutil.which("bisheng")
        if not path:
            raise FileNotFoundError("Load the CANN build environment or pass --cann to this offline compiler")
        resolved = Path(path).resolve()
        candidates = [Path(path).absolute().parent.parent, *resolved.parents]
    else:
        candidates = [Path(root).resolve(strict=True)]
    machine = platform.machine()
    for candidate in candidates:
        arch = candidate / (machine + "-linux")
        if (
            (candidate / "bin/bisheng").is_file()
            and (candidate / "bin/ld.lld").is_file()
            and (arch / "asc/include/kernel_operator.h").is_file()
        ):
            return candidate.resolve(), arch.resolve()
    raise FileNotFoundError("A full CANN development installation with AscendC headers is required")


def build(cann=None, *, destination=BASE, verify_only=False):
    root, arch = toolkit(cann)
    impl = root / "opp/built-in/op_impl/ai_core/tbe/impl"
    asc = impl / "ops_transformer/ascendc"
    mhc = asc / "mega_mhc/op_kernel/arch35"
    original = (mhc / "compute/projection_cube.h").read_text(encoding="utf-8")
    # This decode entry supplies its own fixed tiling data. Only the two
    # unavailable host tiling includes are omitted in this temporary copy.
    cube = re.sub(
        r'^#include "(?:[^"]*mega_mhc_tiling_key\.h|kernel_tiling/kernel_tiling\.h)"\s*$',
        "",
        original,
        flags=re.MULTILINE,
    )
    dest = Path(destination).resolve(strict=True)
    extra = {"p15": "hyper_query.cpp", "x30": "hyper_prefix.cpp", "t37": "hyper_tail.cpp", "a38": "hyper_absorb.cpp"}
    base_flags = ("-DHYPER_BASE_K=256", "-DHYPER_HF=0", "-DHYPER_EARLY=1", "-DHYPER_GATE=1")
    results = {}
    with tempfile.TemporaryDirectory(prefix=".build-ihc-", dir=dest) as tmp:
        work = Path(tmp)
        (work / "hyper_cube.h").write_text(cube, encoding="utf-8")
        inc = arch / "asc/include"
        paths = [
            work,
            mhc,
            impl / "ops_nn/ascendc",
            asc / "common",
            inc,
            inc / "basic_api",
            inc / "adv_api",
            arch / "include",
        ]
        for tag, (_, _, flags) in VARIANTS.items():
            source = BASE / ("ihc28.cpp" if tag == "i28" else extra.get(tag, "hyper_native.cpp"))
            defines = flags if tag in extra else (*base_flags, *flags)
            obj = work / (tag + ".o")
            rel = work / (tag + ".rel.o")
            subprocess.run(
                [
                    str(root / "bin/bisheng"),
                    "-O2",
                    "--npu-arch=dav-3510",
                    "--cce-aicore-only",
                    "-mllvm",
                    "-enable-hiipu-vf-loop-unroll",
                    "-mllvm",
                    "-cce-aicore-dcpreload-args=false",
                    "--cce-disable-vf-stack-reserved-ubuf",
                    "--cce-auto-sync=off",
                    "-std=c++20",
                    "-Wno-deprecated-declarations",
                    *("-I" + str(p) for p in paths),
                    "-x",
                    "asc",
                    *defines,
                    str(source),
                    "-o",
                    str(rel),
                ],
                check=True,
                cwd=work,
            )
            subprocess.run(
                [
                    str(root / "bin/ld.lld"),
                    "-m",
                    "aicorelinux",
                    "-Ttext",
                    "0",
                    "--no-mmap-output-file",
                    str(rel),
                    "-o",
                    str(obj),
                ],
                check=True,
                cwd=work,
            )
            digest = verify(tag, obj.read_bytes())
            (work / (tag + ".sha256")).write_text(digest + "\n", encoding="ascii")
            results[tag] = digest
        if not verify_only:
            for tag in VARIANTS:
                for suffix in (".sha256", ".o"):
                    name = tag + suffix
                    (work / name).replace(dest / name)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cann", type=Path, help="Optional path to an installed CANN toolkit")
    parser.add_argument("--verify-only", action="store_true", help="Compile and check without installing objects")
    cfg = parser.parse_args()
    print(json.dumps(build(cfg.cann, verify_only=cfg.verify_only), indent=2))
