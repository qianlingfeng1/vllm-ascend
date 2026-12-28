# SPDX-License-Identifier: Apache-2.0
import json
import os
import sys
import time
from pathlib import Path

from identity import device_digest, fingerprint

ROOT = Path(__file__).resolve().parent
from layout import ARMS, proof


def load(tag):
    import cannbotdsl as dsl

    p = ROOT / ("a5_" + tag)
    d = json.loads((p / "stamp.json").read_bytes())
    assert (
        d["tag"] == tag
        and d["host"] == fingerprint(p / "program.so")
        and d["meta"] == fingerprint(p / "program.so.meta.json")
    )
    assert d["device"] == device_digest((p / "program.so").read_bytes())
    assert d["source"] == fingerprint(ROOT / (ARMS[tag] + ".py")) and d["layout"] == fingerprint(ROOT / "layout.py")
    fn = dsl.load(str(p / "program.so"))
    assert fn.host_abi_version == 9 and d["contract"] == fn.contract_digest and d["symbol"] == fn.symbol_name
    return fn


def one(t):
    import cannbotdsl
    import torch
    import torch_npu

    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "" and not torch.npu.is_initialized()
    p = ROOT / ("a5_" + t)
    p.mkdir(exist_ok=True)
    if not (p / "stamp.json").exists():
        mod = __import__(ARMS[t])
        proof(t)
        fn = mod.compile_program(t)
        fn.save(str(p / "program.so"))
        obj = dict(
            tag=t,
            device=device_digest((p / "program.so").read_bytes()),
            contract=fn.contract_digest,
            symbol=fn.symbol_name,
            host=fingerprint(p / "program.so"),
            meta=fingerprint(p / "program.so.meta.json"),
            source=fingerprint(ROOT / (ARMS[t] + ".py")),
            layout=fingerprint(ROOT / "layout.py"),
            compiler=str(cannbotdsl.__version__),
        )
        (p / "stamp.json").write_text(json.dumps(obj, indent=2) + "\n")
        fn.close()
    x = load(t)
    x.close()
    assert not torch.npu.is_initialized()
    print("IMAGE_OK", t, fingerprint(p / "stamp.json"), round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    start = time.monotonic()
    for t in sys.argv[1:] or ARMS:
        one(t)
