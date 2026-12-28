# SPDX-License-Identifier: Apache-2.0
"""Only replace the in-place latent addmm_ on the verified M6 capture path."""

import logging
import os
from contextvars import ContextVar

import torch

from .._decode_route_pair import guards
from . import objects

logger = logging.getLogger(__name__)
_ACTIVE = ContextVar("hy4_residual_24", default=None)

_OUTPUT = """
if self.routed_output_transform is not None:
    r = (
        self.routed_output_transform(fused_output)
        if residual is None
        else self.routed_output_transform(fused_output, residual=residual)
    )
    fused_output = r[0] if isinstance(r, tuple) else r
return fused_output
"""
_ADDMM = """
if residual is None:
    return super().forward(x)
assert self.accumulates_residual
return residual.addmm_(x, self.weight.t()), None
"""


def _compatible(runner, dev):
    up = getattr(runner, "routed_output_transform", None)
    parent = type(runner).__base__
    return (
        type(up).__name__ == "LatentUpProjection"
        and type(up).__module__.startswith("vllm.")
        and getattr(up, "accumulates_residual", False) is True
        and getattr(up, "tp_size", 1) == 1
        and up.prefix.endswith(".mlp.routed_expert_up_proj")
        and guards._plain(up, "up")
        and up.weight.device == dev
        and not runner._can_overlap_sp_shared_with(up)
        and "apply_routed_output_transform" not in vars(runner)
        and guards._matches(getattr(parent, "apply_routed_output_transform", None), _OUTPUT)
        and guards._matches(type(up).forward, _ADDMM)
    )


def _weight(up):
    # Keep the original base Tensor for the reference operation.
    w = up.weight.detach()
    if type(w) is not torch.Tensor or w.data_ptr() != up.weight.data_ptr():
        return None
    return w


_K_PANEL = 384


def _pack(w):
    # Output order [K panel, N shard, K/16, 128 columns, BF16 lane].
    p = _K_PANEL
    tile = w.view(24, 128, 1536 // p, p // 16, 16).permute(2, 0, 3, 1, 4)
    # Allocate the base tensor in two dimensions. Do not expose the
    # contiguous 5D temporary's storage descriptor to the ND-only DSL.
    src = tile.contiguous().view(-1, p * 128)
    packed = torch.empty((24 * (1536 // p), 128 * p), device=w.device, dtype=w.dtype)
    packed.copy_(src)
    torch.npu.current_stream().synchronize()
    return packed


def _valid(tile, dev):
    p = _K_PANEL
    return (
        type(tile) is torch.Tensor
        and tile.device == dev
        and tile.dtype == torch.bfloat16
        and tuple(tile.shape) == (24 * (1536 // p), 128 * p)
        and tile.is_contiguous()
        and tile.data_ptr() % 32 == 0
        and guards._nd(tile)
    )


def _version(weight):
    # Inference tensors may lack version counters. The separate opt-in
    # requires a static model for the whole lifetime of the captured graph.
    try:
        return weight._version
    except RuntimeError:
        return None


def _verify(program, w, tile):
    index = torch.arange(6 * 3072, dtype=torch.int32, device=w.device).view(6, 3072)
    for a, b in ((23, 37), (139, 251)):
        x = ((((index[:, :1536] * a) % 1021).float() - 510) / 256).bfloat16().contiguous()
        residual = ((((index * b) % 1021).float() - 510) / 128).bfloat16()
        expected = residual.clone().addmm_(x, w.t())
        original = residual.data_ptr()
        # Eager verification only. The captured decode path has no host fence.
        torch.npu.current_stream().synchronize()
        actual = objects.project(program, x, tile, residual)
        torch.npu.current_stream().synchronize()
        if actual is not residual or actual.data_ptr() != original:
            logger.warning("HY4 residual_24 in-place identity failed")
            return False
        left = actual.view(torch.uint8).cpu()
        right = expected.view(torch.uint8).cpu()
        if not torch.equal(left, right):
            changed = left.ne(right)
            logger.warning(
                "HY4 residual_24 verification case %s, differing bytes %s of %s",
                a,
                int(changed.sum()),
                left.numel(),
            )
            return False
    return True


def prepare(layer):
    """Invoked only after the original routing preflight succeeded on the 9572."""
    if not os.environ.get("HY4_RESIDUAL24_DIR") or not getattr(layer, "_route_pair", None):
        return
    if os.environ.get("HY4_RESIDUALNZ_STATIC") != "1" or torch.npu.is_current_stream_capturing():
        return
    runner = layer.experts
    _, dev = layer._route_pair
    if not _compatible(runner, dev):
        logger.warning("HY4 residual_24 native fallback on %s, incompatible up projection", layer.gate.prefix)
        return
    up = runner.routed_output_transform
    weight = _weight(up)
    if weight is None:
        logger.warning("HY4 residual_24 unsupported weight view on %s", up.prefix)
        return
    try:
        program = objects.load()
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        logger.warning("HY4 residual_24 unavailable on %s, %s", up.prefix, exc)
        return
    tile = _pack(weight)
    if not _valid(tile, dev):
        logger.warning("HY4 residual_24 invalid packed descriptor on %s, retaining native addmm_", up.prefix)
        return
    if not guards.separate(tile, weight):
        logger.warning("HY4 residual_24 weight alias on %s, retaining native addmm_", up.prefix)
        return
    if not _verify(program, weight, tile):
        logger.warning("HY4 residual_24 preflight rejected %s, retaining native addmm_", up.prefix)
        return
    layer._residual24 = (program, dev, id(up), weight.data_ptr(), id(up.weight), _version(up.weight), tile)
    runner._hy4_residual24 = try_up
    logger.info("HY4 residual_24 ND p384d2 prepared %s", up.prefix)


def call(layer, latent, logits, shared_input):
    """Bind just this capture of the runner. No token or tensor survives the call."""
    runner = layer.experts
    state = getattr(layer, "_residual24", None)
    if state is None:
        return runner(hidden_states=latent, router_logits=logits, shared_experts_input=shared_input)
    token = _ACTIVE.set((runner, state))
    try:
        return runner(hidden_states=latent, router_logits=logits, shared_experts_input=shared_input)
    finally:
        _ACTIVE.reset(token)


def try_up(runner, x, shared):
    active = _ACTIVE.get()
    if active is None or active[0] is not runner:
        return None
    program, dev, owner, address, parameter, version, tile = active[1]
    if (
        not torch.npu.is_current_stream_capturing()
        or not guards.tensor(x, dev, 1536)
        or not guards.tensor(shared, dev, 3072)
        or not _compatible(runner, dev)
        or id(runner.routed_output_transform) != owner
    ):
        return None
    up = runner.routed_output_transform
    w = _weight(up)
    if (
        w is None
        or w.data_ptr() != address
        or id(up.weight) != parameter
        or _version(up.weight) != version
        or not _valid(tile, dev)
        or not guards.separate(x, shared, w, tile)
    ):
        return None
    # Fail before launch or let the error propagate. A second addmm_ after
    # any in-place write would double the projection contribution.
    result = objects.project(program, x, tile, shared)
    logger.warning("HY4 residual_24 packed p384d2 captured %s", up.prefix)
    return result
