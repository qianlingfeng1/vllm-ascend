"""Build isolated native QML, with no NPU initialization and no installed file changes."""

import ast
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import host
import runtime
from transform import TAGS, transform

HERE = Path(__file__).resolve().parent


def generate(tag, path):
    assert host.SOURCE_HASH == runtime.fingerprint(path)
    code = transform(path.read_text("utf-8"), tag)
    ast.parse(code)
    return code, hashlib.sha256(code.encode()).hexdigest()


def build(tag):
    import torch
    import torch_npu  # noqa: F401

    assert tag in TAGS and not torch.npu.is_initialized()
    installed = host.vendor()
    src, digest = generate(tag, Path(installed.__file__))
    target = HERE / "bin" / tag
    target.mkdir(parents=True, exist_ok=True)
    key = installed.program_parameters(6, 3072, 1024, 64, 192, 64, 1, 0, True, 28).native_key
    print("START", tag, digest, key, flush=True)
    path = target / ("qml28_" + tag + ".py")
    if path.exists() and path.read_text() != src:
        raise ValueError("Output directory already holds a different variant")
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    before = time.monotonic()
    binary = target / "window.so"
    program = module._program(*key)
    assert not torch.npu.is_initialized()
    print("ABI", program.host_abi_version, program.contract_digest, flush=True)
    program.save(str(binary))
    side = target / "window.so.meta.json"
    receipt = {
        "source": digest,
        "kernel": runtime.device_digest(binary.read_bytes()),
        "host": runtime.fingerprint(binary),
        "metadata": runtime.fingerprint(side),
    }
    loaded = installed.dsl.load(str(binary))
    try:
        bound = host.bind(installed, loaded)
        assert bound._program(*key) is loaded
    finally:
        loaded.close()
        module.close_programs()
    assert not torch.npu.is_initialized()
    (target / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "READY",
        tag,
        round(time.monotonic() - before, 3),
        receipt,
        "initialized",
        torch.npu.is_initialized(),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        for tag in TAGS:
            print(tag, generate(tag, Path(os.environ["HY4_QML_SOURCE"]))[1])
    else:
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "" or len(os.sched_getaffinity(0)) > 2 or os.nice(0) < 12:
            raise RuntimeError("Compiler needs no visible devices, nice >=12 and at most two CPUs")
        build(sys.argv[1])
