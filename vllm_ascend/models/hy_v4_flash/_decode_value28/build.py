# SPDX-License-Identifier: Apache-2.0
"""Build or check both optional A5 programs in a local package without an NPU."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def build(check):
    os.environ.setdefault("CANNBOTDSL_NPU_ARCH", "dav-3510")
    import torch
    import torch_npu  # noqa: F401
    from value_binary import MODE, folder, load, metadata

    if torch.npu.is_initialized():
        raise RuntimeError("Use a fresh CPU-only build process")
    for masked in (True, False):
        dst = folder(masked)
        if not check and not dst.exists():
            from value_kernel import program

            dst.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".build-", dir=dst.parent) as tmp:
                root = Path(tmp) / dst.name
                root.mkdir()
                compiled = program(6, masked, MODE)
                compiled.save(str(root / "program.so"))
                record = metadata(root, masked)
                (root / "program.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
                load(root, masked).close()
                root.rename(dst)
        loaded = load(dst, masked)
        loaded.close()
        if torch.npu.is_initialized():
            raise RuntimeError("Device initialization during offline validation")
        print(MODE, dst.name, metadata(dst, masked)["device"], "npu_initialized=False", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Load prebuilt programs without rebuilding")
    build(parser.parse_args().check)
