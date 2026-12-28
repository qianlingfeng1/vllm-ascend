# SPDX-License-Identifier: Apache-2.0
"""Build only in a CANN development environment before launching workers."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import objects
else:
    import objects


def main():
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "":
        raise RuntimeError("use an empty ASCEND_RT_VISIBLE_DEVICES for CPU-only compilation")
    if os.environ.setdefault("CANNBOTDSL_NPU_ARCH", objects.ARCH) != objects.ARCH:
        raise RuntimeError("incorrect NPU architecture")
    import cannbotdsl as dsl
    import torch
    import torch_npu  # noqa: F401

    if __package__:
        from . import kernel
    else:
        import kernel

    root = objects.folder()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if torch.npu.is_initialized():
        raise RuntimeError("unexpected NPU initialization")
    program = kernel.compile_program()
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "route.so"
        program.save(str(path))
        data = {"metadata": objects.metadata(dsl, path), "abi": program.contract_digest, "symbol": program.symbol_name}
        meta = path.with_suffix(".json")
        meta.write_text(json.dumps(data, sort_keys=True) + "\n")
        for item in (path, path.with_suffix(".so.meta.json"), meta):
            item.replace(root / item.name)
    objects.load()
    if torch.npu.is_initialized():
        raise RuntimeError("unexpected NPU initialization")
    print("ROUTE_BUILD", json.dumps(data, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
