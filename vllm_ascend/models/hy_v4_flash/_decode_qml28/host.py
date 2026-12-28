# SPDX-License-Identifier: Apache-2.0
"""Isolated CANN host bindings for a verified, already-loaded program.

Callers provide the registered CANN version's original input checks, C8
layout, allocation and launch argument construction. The module-local
dispatch selects exactly one precompiled program. No shared state changes.
"""
from hashlib import sha256
import importlib
from pathlib import Path
from types import FunctionType, SimpleNamespace


SOURCE_HASH = "5525eddec97f2e030987d214d88626029203fbb1893abe688406067e77c3c5d8"
CONTRACT = "5c2effa4842ccd941f16442ecb834d5a17797b842a8d0fb988bd9d5fc821bed1"
ABI = 9


def vendor():
    installed = importlib.import_module("cann_ops_transformer.ops.attention.quant_mla_prolog.op_dsl.quant_mla_prolog")
    path = Path(installed.__file__)
    if path.suffix != ".py" or sha256(path.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Unsupported CANN QML host")
    return installed


def private_function(original, namespace):
    if not isinstance(original, FunctionType) or original.__closure__:
        raise ValueError("Unexpected CANN host signature")
    result = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__)
    result.__kwdefaults__ = original.__kwdefaults__
    return result


def bind(installed, program):
    """Bind only the two host functions which refer to the native program."""
    if program.host_abi_version != ABI or program.contract_digest != CONTRACT:
        raise ValueError("Unsupported QML binary ABI")
    signatures = {installed.program_parameters(n, 3072, 1024, 64, 192, 64, 1, 0, True, 28).native_key
                  for n in range(1, 13)}
    if len(signatures) != 1:
        raise ValueError("Small-window native contract changed")
    expected = signatures.pop()
    if ("_program" not in installed.execute_async.__code__.co_names
            or "execute_async" not in installed.quant_mla_prolog_native.__code__.co_names):
        raise ValueError("Unrecognized CANN host dispatch")

    def select(*key):
        if key != expected:
            raise ValueError("Unverified QML tiling requested")
        return program

    namespace = vars(installed).copy()
    namespace["_program"] = select
    namespace["execute_async"] = private_function(installed.execute_async, namespace)
    call = private_function(installed.quant_mla_prolog_native, namespace)
    return SimpleNamespace(quant_mla_prolog_native=call, WQrQuantMode=installed.WQrQuantMode,
                           QkvQuantMode=installed.QkvQuantMode, RopeMode=installed.RopeMode,
                           program_parameters=installed.program_parameters, get_core_num=installed.get_core_num,
                           _program=select)
