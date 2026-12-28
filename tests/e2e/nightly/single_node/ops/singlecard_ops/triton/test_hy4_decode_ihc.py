# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Checks the optional A5 decode object against the unmodified MegaMHC path."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.models.hy_v4_flash._decode_ihc import load
from vllm_ascend.models.hy_v4_flash._decode_ihc.hyper_toolchain import checked_object


def test_no_kernel_or_stale_artifact(tmp_path):
    assert checked_object("v5", tmp_path) is None
    (tmp_path / "v5.o").write_bytes(b"not a valid kernel")
    with pytest.raises(ValueError):
        checked_object("v5", tmp_path)


@pytest.mark.parametrize("n", [1, 5, 6, 12])
@pytest.mark.parametrize("share", [False, True])
@torch.inference_mode()
def test_boundary(n, share):
    if checked_object("v5") is None:
        pytest.skip("Optional decode object is absent")
    from cann_ops_transformer.ops import mega_mhc

    op = load("v5", torch.npu.current_device())
    assert op is not None
    gen = torch.Generator().manual_seed(191086 + n)

    def sample(*shape, bf=False):
        source = torch.randn(shape, generator=gen)
        return source.to(device="npu", dtype=torch.bfloat16 if bf else torch.float32)

    x = sample(n, 3072, bf=True)
    residual = sample(n, 4, 3072, bf=True)
    post = sample(n, 4).sigmoid() * 2
    params = (sample(24, 12288) / 128, sample(3), sample(24), sample(3072))
    params[0][8:].zero_()
    params[1][2:].zero_()
    params[2][8:].zero_()
    identity = torch.eye(4, dtype=torch.float32).expand(n, 4, 4).contiguous().to("npu")
    norm = SimpleNamespace(variance_epsilon=1e-5)
    pre = SimpleNamespace(hc_mult=4, hc_eps=1e-6, magnitude=2.0, layernorm_epsilon=1e-5)

    def candidate(a):
        return op(a, residual, post, params, identity, pre, norm, share=share)

    assert candidate(x[:0]) is None and candidate(x.float()) is None
    assert candidate(x[:, ::2]) is None

    def check(a, b):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

    def compare(out):
        r, g, _, _, h, _, _ = mega_mhc(
            x,
            residual,
            post.unsqueeze(-1),
            *params,
            comb_res_mix=identity,
            rms_norm_eps=norm.variance_epsilon,
            hc_norm_eps=pre.layernorm_epsilon,
            hc_pre_eps=pre.hc_eps,
            hc_post_scale=pre.magnitude,
        )
        if share:
            q, s = torch_npu.npu_dynamic_mx_quant(h, dst_type=torch.float8_e4m3fn, scale_alg=0)
            check(q, out[0].quantized)
            check(s.view(torch.uint8).reshape(n, 48, 2), out[0].scale.view(torch.uint8).reshape(n, 48, 2))
        else:
            check(h, out[0])
        check(g.squeeze(-1) + pre.hc_eps, out[1])
        check(r, out[2])

    compare(candidate(x))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        result = candidate(x)
    for factor in (0.0, 1.0, 10.0):
        x.copy_(sample(n, 3072, bf=True) * factor)
        graph.replay()
        compare(result)
