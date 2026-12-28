# SPDX-License-Identifier: Apache-2.0
"""Only opt in on the tested Ascend 950DT_9572. The two router inputs remain unpacked."""

import logging
import os

import torch
from torch.nn import functional as F

from .._decode_residual24 import runtime as residual24
from . import guards, objects

logger = logging.getLogger(__name__)


def _same(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8).cpu(), b.contiguous().view(torch.uint8).cpu())
    )


def _verify(program, gate, down):
    # Preflight exercises the worker's actual FP32 arithmetic mode and BF16
    # down projection without touching request buffers or consuming RNG state.
    t = torch.arange(6 * 3072, dtype=torch.int32, device=gate.device).reshape(6, 3072)
    for stride, mul in ((31, 1 / 256), (367, 1 / 32)):
        x = ((((t * stride + 47) % 1009).float() - 504) * mul).bfloat16()
        expected = F.linear(x.float(), gate), F.linear(x, down)
        actual = objects.project(program, x, gate, down)
        if not all(_same(a, b) for a, b in zip(expected, actual, strict=True)):
            return False
    return True


def prepare(layer):
    """Load only on explicit request during an uncaptured warmup."""
    if hasattr(layer, "_route_pair") or torch.compiler.is_compiling() or torch.is_grad_enabled():
        return
    if not os.environ.get("HY4_ROUTE_PAIR_DIR") or layer.gate.weight.device.type != "npu":
        layer._route_pair = None
        return
    if torch.npu.is_current_stream_capturing():
        return
    layer._route_pair = None
    gate = layer.gate
    dev = gate.weight.device
    if str(torch.npu.get_device_name(dev.index)) != "Ascend950DT_9572":
        return
    if not guards.eligible(layer):
        logger.warning("HY4 route_pair native fallback on %s, incompatible projection", gate.prefix)
        return
    try:
        program = objects.load()
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        logger.warning("HY4 route_pair unavailable on %s, %s", gate.prefix, exc)
        return
    if not _verify(program, gate.weight, layer.experts.routed_input_transform.weight):
        logger.warning("HY4 route_pair byte mismatch on %s, using native projection", gate.prefix)
        return
    layer._route_pair = (program, dev)
    residual24.prepare(layer)


def try_decode(layer, x, batch, *, wide=None):
    state = getattr(layer, "_route_pair", None)
    if state is None or torch.compiler.is_compiling() or not guards.decode_batch(batch):
        return None
    program, dev = state
    if (
        not torch.npu.is_current_stream_capturing()
        or not guards.tensor(x, dev, 3072)
        or not guards.eligible(layer)
        or layer.gate.weight.device != dev
    ):
        return None
    gate = layer.gate.weight
    runner = layer.experts
    down = runner.routed_input_transform.weight
    if not guards.separate(x, gate, down):
        return None
    # This is the runner's existing pre-applied latent interface. Keep the
    # original 3072-wide input for the local shared branch and leave native
    # TopK, MC2 counts, GMM and the shared branch's stream events untouched.
    logits, latent = objects.project(program, x, gate, down, wide=wide)
    logger.warning("HY4 route_pair captured %s", layer.gate.prefix)
    return residual24.call(layer, latent, logits, x)
