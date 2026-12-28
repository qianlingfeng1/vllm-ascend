# SPDX-License-Identifier: Apache-2.0
"""Offline export only. No NPU context is initialized by the compiler."""

import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from identity import device_digest, fingerprint

ROOT = Path(__file__).resolve().parent


def one(tag):
    import cannbotdsl as dsl
    import torch
    import torch_npu
    from attn28 import compile_program
    from layout import parameters

    assert not torch.npu.is_initialized()
    print("CONFIG", tag, parameters(tag), flush=True)
    t = time.monotonic()
    program = compile_program(tag)
    with TemporaryDirectory(dir=ROOT, prefix=".offline-") as temp:
        folder = Path(temp) / "target"
        folder.mkdir()
        lib = folder / "attn.so"
        side = folder / "attn.so.meta.json"
        program.save(str(lib))
        loaded = dsl.load(str(lib))
        try:
            assert loaded.contract_digest == program.contract_digest and loaded.symbol_name == program.symbol_name
            info = dict(
                tag=tag,
                host=fingerprint(lib),
                metadata=fingerprint(side),
                kernel=device_digest(lib.read_bytes()),
                symbol=loaded.symbol_name,
                abi=loaded.contract_digest,
                spec=parameters(tag),
                version=str(dsl.__version__),
                layout=fingerprint(ROOT / "layout.py"),
                source=fingerprint(ROOT / "attn28.py"),
            )
            assert not torch.npu.is_initialized()
            (folder / "build.json").write_bytes((json.dumps(info, indent=2) + "\n").encode())
            out = ROOT / ("a5_" + tag)
            if out.exists():
                prior = json.loads((out / "build.json").read_bytes())
                assert (
                    prior["kernel"] == info["kernel"]
                    and prior["layout"] == info["layout"]
                    and prior["source"] == info["source"]
                )
            else:
                folder.rename(out)
            print(
                "READY",
                tag,
                info["kernel"],
                fingerprint(out / "build.json"),
                round(time.monotonic() - t, 3),
                "npu_initialized=False",
                flush=True,
            )
        finally:
            loaded.close()
            program.close()


if __name__ == "__main__":
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == ""
    assert os.environ["CANNBOTDSL_NPU_ARCH"] == "dav-3510"
    for tag in sys.argv[1:]:
        one(tag)
