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
    path = os.environ.get("HY4_ROUTE_PAIR_DIR")
    if not path or not Path(path).is_absolute():
        raise ValueError("set HY4_ROUTE_PAIR_DIR to an absolute private build directory")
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
    spec = json.loads((root / "route.json").read_bytes())
    import cannbotdsl as dsl

    path = root / "route.so"
    if metadata(dsl, path) != spec["metadata"]:
        raise ValueError("incompatible route_pair binary")
    obj = dsl.load(str(path))
    if obj.contract_digest != spec["abi"] or obj.symbol_name != spec["symbol"]:
        raise RuntimeError("route_pair ABI mismatch")
    return obj


def project(program, x, gate, down, *, wide=None):
    """Caller validates ND shapes and types before entering the captured path."""
    if wide is None:
        wide = x.float()
    else:
        import torch
        import torch_npu

        if not (
            wide.dtype == torch.float32
            and wide.device == x.device
            and wide.shape == x.shape == (6, 3072)
            and wide.is_contiguous()
            and wide.data_ptr() % 32 == 0
            and torch_npu.get_npu_format(wide) == 2
        ):
            wide = x.float()
    tmp = wide.new_empty((72, 512))
    latent = x.new_empty((6, 1536))
    logits = wide.new_empty((6, 512))
    program(x, wide, gate.detach(), down.detach(), tmp, latent, logits)
    return logits, latent
