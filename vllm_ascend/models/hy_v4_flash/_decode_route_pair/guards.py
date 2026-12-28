# SPDX-License-Identifier: Apache-2.0
"""Keep other models, unverified vLLM branches and padded decode on native paths."""

import ast
import inspect
from functools import lru_cache
from itertools import pairwise
from textwrap import dedent

import torch
import torch_npu

SPECS = {
    "gate": ((512, 3072), torch.float32),
    "down": ((1536, 3072), torch.bfloat16),
    "up": ((3072, 1536), torch.bfloat16),
}

_INPUT = """
if self.routed_input_transform is not None:
    result = self.routed_input_transform(hidden_states)
    if isinstance(result, tuple):
        return result[0], hidden_states
    return result, hidden_states
return hidden_states, hidden_states if self._shared_experts is not None else None
"""


@lru_cache(maxsize=16)
def _matches(fn, source):
    # Checking just the class name or return shape cannot prove addmm_ semantics.
    try:
        (fn_node,) = ast.parse(dedent(inspect.getsource(fn))).body
        if not isinstance(fn_node, ast.FunctionDef) or fn_node.decorator_list:
            return False
        nodes = fn_node.body[1:] if ast.get_docstring(fn_node) is not None else fn_node.body
        return ast.dump(ast.Module(body=nodes, type_ignores=[])) == ast.dump(ast.parse(source))
    except (SyntaxError, OSError, TypeError, ValueError):
        return False


def _nd(t):
    fmt = torch_npu.get_npu_format(t)
    return fmt == 2 or str(fmt).split(".")[-1] in ("ND", "FORMAT_ND")


def _hooks(module):
    return any(
        getattr(module, name, None)
        for name in ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
    )


def _plain(lin, name):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if (
        lin is None
        or _hooks(lin)
        or "forward" in vars(lin)
        or getattr(lin, "_compiled_call_impl", None) is not None
        or getattr(lin, "lora_layer", None) is not None
        or getattr(lin, "lora_a_stacked", None) is not None
        or getattr(lin, "padding_size", 0)
        or getattr(lin, "tp_size", 1) not in (None, 1)
        or getattr(lin, "bias", None) is not None
        or getattr(lin, "skip_bias_add", False)
        or not isinstance(getattr(lin, "quant_method", None), UnquantizedLinearMethod)
        or type(lin.quant_method).__name__
        not in (
            "AscendUnquantizedLinearMethod",
            "UnquantizedLinearMethod",
            "_FlashRouterLinearMethod",
            "_AscendFlashRouterLinearMethod",
        )
    ):
        return False
    op = getattr(lin, "custom_op", None)
    if op is not None:
        from vllm_ascend.ops.linear_op import CustomReplicatedOp

        if (
            type(op) is not CustomReplicatedOp
            or op.layer is not lin
            or op.bias is not None
            or op.quant_method is not lin.quant_method
            or op.tp_size != 1
        ):
            return False
    shape, dtype = SPECS[name]
    w = lin.weight
    return (
        w.dtype == dtype
        and tuple(w.shape) == shape
        and w.device.type == "npu"
        and w.is_contiguous()
        and w.data_ptr() % 32 == 0
        and _nd(w)
    )


def common(layer):
    runner = layer.experts
    cfg = runner.moe_config
    g = torch.nn.modules.module
    return (
        type(layer).__name__ == "AscendFlashMoE"
        and type(runner).__name__ == "AscendMoERunner"
        and not any(
            getattr(g, "_global_" + suffix, None)
            for suffix in ("forward_hooks", "forward_pre_hooks", "backward_hooks", "backward_pre_hooks")
        )
        and not _hooks(runner)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and cfg.tp_group.world_size == 1
        and not cfg.is_sequence_parallel
        and not runner.is_internal_router
        and not runner._use_latent_moe_overlap()
        and not getattr(runner, "_megamoe_shared_expert_fused", False)
        and not getattr(runner, "_shared_gate_add_enabled", False)
        and getattr(runner, "ascend_shared_experts", None) is not None
        and getattr(runner.ascend_shared_experts, "lora_context", None) is None
        and getattr(runner.routed_experts, "_ascend_moe_lora_context", None) is None
    )


def decode_batch(batch):
    # The HY4 metadata contract is CPU tuples. A device tensor here must
    # never be inspected (a truth-value test would synchronize during capture).
    flags = getattr(batch, "prefill_reqs", None)
    offsets = getattr(batch, "query_start_loc", None)
    precise = getattr(batch, "precise_decode_reqs", None)
    return (
        type(flags) is tuple
        and len(flags) == 1
        and flags[0] is False
        and type(offsets) is tuple
        and len(offsets) == 2
        and all(type(x) is int for x in offsets)
        and offsets == (0, 6)
        and type(precise) is tuple
        and len(precise) <= 1
        and all(type(x) is bool for x in precise)
    )


def tensor(t, device, width):
    return (
        type(t) is torch.Tensor
        and t.dtype == torch.bfloat16
        and t.device == device
        and tuple(t.shape) == (6, width)
        and t.is_contiguous()
        and t.data_ptr() % 32 == 0
        and _nd(t)
    )


def separate(*tensors):
    spans = sorted((t.data_ptr(), t.data_ptr() + t.element_size() * t.numel()) for t in tensors)
    return all(u[1] <= v[0] for u, v in pairwise(spans))


def eligible(layer):
    if not common(layer):
        return False
    gate = layer.gate
    runner = layer.experts
    down = runner.routed_input_transform
    parent = type(runner).__base__
    scheme = getattr(runner.routed_experts.quant_method, "quant_method", None)
    return (
        type(gate).__name__ == "FlashGateLinear"
        and _plain(gate, "gate")
        and gate.prefix.endswith(".mlp.gate")
        and getattr(gate, "return_bias", True)
        and gate.out_dtype == torch.float32
        and torch.npu.matmul.cube_math_type == torch.npu.CubeMathType.KEEP_DTYPE
        and type(down).__name__ in ("ReplicatedLinear", "AscendReplicatedLinear")
        and _plain(down, "down")
        and down.prefix.endswith(".mlp.routed_expert_down_proj")
        and gate.weight.device == down.weight.device
        and not runner._can_overlap_sp_shared_with(down)
        and parent.__name__ == "MoERunner"
        and "apply_routed_input_transform" not in vars(runner)
        and _matches(getattr(parent, "apply_routed_input_transform", None), _INPUT)
        and runner.overlap_local_shared
        and getattr(scheme, "prefer_mc2_counts", False) is True
    )
