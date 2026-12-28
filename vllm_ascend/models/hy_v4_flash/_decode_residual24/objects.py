# SPDX-License-Identifier: Apache-2.0
"""Shared artifact contract. Only an explicit offline build writes to disk."""

import json
import os
import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

ARCH = "dav-3510"


def folder():
    path = os.environ.get("HY4_RESIDUAL24_DIR")
    if not path or not Path(path).is_absolute():
        raise ValueError("set HY4_RESIDUAL24_DIR to an absolute private build directory")
    return Path(path)


def metadata(dsl, path):
    import torch
    import torch_npu

    source = Path(__file__).with_name("kernel.py").read_bytes().replace(b"\r\n", b"\n")
    return {
        "arch": ARCH,
        "python": list(sys.version_info[:2]),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "dsl": str(getattr(dsl, "__version__", None)),
        "source": sha256(source).hexdigest(),
        "so": sha256(path.read_bytes()).hexdigest(),
        "sidecar": sha256(path.with_suffix(".so.meta.json").read_bytes()).hexdigest(),
    }


@lru_cache(maxsize=1)
def load():
    if os.environ.get("CANNBOTDSL_NPU_ARCH", ARCH) != ARCH:
        raise ValueError("requires dav-3510")
    root = folder()
    spec = json.loads((root / "up.json").read_bytes())
    import cannbotdsl as dsl

    path = root / "up.so"
    if metadata(dsl, path) != spec["metadata"]:
        raise ValueError("incompatible residual_24 binary")
    obj = dsl.load(str(path))
    if obj.contract_digest != spec["abi"] or obj.symbol_name != spec["symbol"]:
        raise RuntimeError("residual_24 ABI mismatch")
    return obj


def project(program, x, w, residual):
    """Native residual.addmm_ updates the same external tensor."""
    program(x, w, residual, residual)
    return residual
