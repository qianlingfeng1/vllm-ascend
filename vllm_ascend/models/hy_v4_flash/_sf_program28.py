# SPDX-License-Identifier: Apache-2.0
"""Load one measured sparse image and preserve the BF16 projection boundary."""
import atexit
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch

from ._decode_value28.value_binary import device_digest, fingerprint

_TAG = "t28"
_STAMP = "eb09448a18063918ba5a63913b05b06963523094fdf68e56c0e99ed49e550f7a"
_CONTRACT = "9aae2edd097354a27217b8373147f520a5dc1a56e2896218b39616efe78903d6"
_LOG = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _resolve(pid, device, directory):
    import cannbotdsl

    if pid != os.getpid() or os.getenv("CANNBOTDSL_NPU_ARCH", "dav-3510") != "dav-3510":
        raise ValueError("Unexpected process or CANN target")
    props = torch.npu.get_device_properties(device)
    if (props.name, props.cube_core_num, props.vector_core_num) != ("Ascend950DT_9572", 28, 56):
        raise ValueError("Unsupported sparse hardware quota")
    root = Path(directory) / ("a5_" + _TAG)
    stamp = root / "stamp.json"
    binary = root / "program.so"
    metadata = root / "program.so.meta.json"
    if not all(path.is_file() and path.resolve() == path for path in (stamp, binary, metadata)):
        raise ValueError("Use a regular file with an absolute path")
    if fingerprint(stamp) != _STAMP:
        raise ValueError("Unexpected sparse stamp")
    record = json.loads(stamp.read_bytes())
    if not (
        record["tag"] == _TAG
        and record["compiler"] == str(cannbotdsl.__version__)
        and record["contract"] == _CONTRACT
        and record["host"] == fingerprint(binary)
        and record["meta"] == fingerprint(metadata)
        and record["device"] == device_digest(binary.read_bytes())
    ):
        raise ValueError("Sparse input manifest does not match the measured program")
    fn = cannbotdsl.load(str(binary))
    if (
        fn.host_abi_version != 9
        or fn.contract_digest != _CONTRACT
        or fn.symbol_name != record["symbol"]
        or fn.symbol_name != "run_" + _CONTRACT[:32]
    ):
        fn.close()
        raise ValueError("Incompatible sparse signature")
    atexit.register(fn.close)
    return fn
