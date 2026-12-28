# SPDX-License-Identifier: Apache-2.0
"""Offline-only dav-3510 kernels for direct ND routing and latent projection."""

import cannbotdsl as dsl
from cann_ops_transformer.ops.attention.quant_mla_prolog.op_dsl.quant_mla_prolog import (
    WKB_WEIGHT_L2_CACHE_CTL,
    accumulator,
    buffer,
    copy,
    copy_plan,
    make_tensor_view,
    ring_buffer,
)
from cannbotdsl import MemLoc, ProfileSpec, Tensor, dtypes, host, jit, kernel, vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.tensor import tile_slice


@kernel(
    profile=ProfileSpec(
        name="hy4_nd_route_partial",
        op_type="hy4_nd_route_partial",
        inputs=("x", "w"),
        outputs=("y",),
    )
)
class _GateSplit:
    def __init__(self, panel, step, ahead, bypass):
        self.panel = panel
        self.step = step
        self.ahead = ahead
        self.l2 = WKB_WEIGHT_L2_CACHE_CTL if bypass else None

    def __call__(self, x: Tensor, w: Tensor, y: Tensor):
        rows = 6
        cols = 256
        k = 256
        panel = self.panel
        step = self.step
        panels = k // panel
        bf = dtypes.float32
        load = copy_plan(format_transform="nd2nz")
        ax = ring_buffer(MemLoc.L1, (16, k), bf, depth=1)
        bw = ring_buffer(MemLoc.L1, (cols, panel), bf, depth=self.ahead + 1, data_format="nz")
        a = ring_buffer(MemLoc.L0A, (16, step), bf, depth=2)
        b = ring_buffer(MemLoc.L0B, (cols, step), bf, depth=2, data_format="nz")
        c = ring_buffer(MemLoc.L0C, (16, cols), dtypes.float32, depth=1)
        core = get_block_idx()
        copy(
            make_tensor_view(ax.next_write(), shape=(rows, k)),
            tile_slice(x, (rows, k), (0, core // 2)),
            plan=load,
        )
        xx = ax.next_read()
        target, acc = accumulator(c, rows, cols)
        for i in range(panels + self.ahead):
            if i < panels:
                copy(
                    bw.next_write(),
                    tile_slice(w, (cols, panel), (core % 2, (core // 2) * panels + i)),
                    plan=load,
                    l2_cache_ctl=self.l2,
                )
            if i >= self.ahead:
                part_k = i - self.ahead
                ww = bw.next_read()
                for j in range(panel // step):
                    g = part_k * (panel // step) + j
                    tx = tile_slice(xx, (16, step), (0, g))
                    copy(
                        make_tensor_view(a.next_write(), shape=(rows, step)),
                        make_tensor_view(tx, shape=(rows, step)),
                    )
                    copy(b.next_write(), tile_slice(ww, (cols, step), (0, j)))
                    matmul(
                        target,
                        make_tensor_view(a.next_read(), shape=(rows, step)),
                        b.next_read(),
                        init=g == 0,
                    )
        c.next_read()
        copy(tile_slice(y, (6, cols), (core // 2, core % 2)), acc)


@kernel(
    profile=ProfileSpec(
        name="hy4_nd_route_down_reduce",
        op_type="hy4_nd_route_down_reduce",
        inputs=("x", "w", "partial"),
        outputs=("latent", "logits"),
    )
)
class _DownReduce:
    """Each of 24 Cubes runs 64 latent channels while two vector lanes
    independently fold 64 gate logits each, covering all 6 x 512 logits.
    """

    def __init__(self):
        self.panel = 1024
        self.step = 256
        self.ahead = 2
        self.l2 = WKB_WEIGHT_L2_CACHE_CTL

    @jit
    def reduce(self, x, y, core):
        v = buffer(MemLoc.UB, (12, 64), dtypes.float32)
        out = buffer(MemLoc.UB, (1, 64), dtypes.float32)
        src = make_tensor_view(x, shape=(12, 3072), data_format="nd")
        copy(v, tile_slice(src, (12, 64), (0, core)))
        with vf(mode="simd"):
            valid = rr.update_mask(64, elem_bits=32)[0]
            total = rr.vadd(rr.vload(v, 0), rr.vload(v, 64), mask=valid)
            total = rr.vadd(total, rr.vload(v, 128), mask=valid)
            total = rr.vadd(total, rr.vload(v, 192), mask=valid)
            total = rr.vadd(total, rr.vload(v, 256), mask=valid)
            total = rr.vadd(total, rr.vload(v, 320), mask=valid)
            total = rr.vadd(total, rr.vload(v, 384), mask=valid)
            total = rr.vadd(total, rr.vload(v, 448), mask=valid)
            total = rr.vadd(total, rr.vload(v, 512), mask=valid)
            total = rr.vadd(total, rr.vload(v, 576), mask=valid)
            total = rr.vadd(total, rr.vload(v, 640), mask=valid)
            total = rr.vadd(total, rr.vload(v, 704), mask=valid)
            rr.vstore(out, 0, total, valid)
        copy(tile_slice(y, (1, 64), (core // 8, core % 8)), out)

    @jit
    def latent(self, x, w, y):
        rows = 6
        cols = 64
        k = 3072
        panel = self.panel
        step = self.step
        panels = k // panel
        bf = dtypes.bfloat16
        load = copy_plan(format_transform="nd2nz")
        ax = ring_buffer(MemLoc.L1, (16, k), bf, depth=1)
        bw = ring_buffer(MemLoc.L1, (cols, panel), bf, depth=self.ahead + 1, data_format="nz")
        a = ring_buffer(MemLoc.L0A, (16, step), bf, depth=2)
        b = ring_buffer(MemLoc.L0B, (cols, step), bf, depth=2, data_format="nz")
        c = ring_buffer(MemLoc.L0C, (16, cols), dtypes.float32, depth=1)
        core = get_block_idx()
        copy(make_tensor_view(ax.next_write(), shape=(rows, k)), x, plan=load)
        xx = ax.next_read()
        target, acc = accumulator(c, rows, cols)
        for i in range(panels + self.ahead):
            if i < panels:
                copy(
                    bw.next_write(),
                    tile_slice(w, (cols, panel), (core, i)),
                    plan=load,
                    l2_cache_ctl=self.l2,
                )
            if i >= self.ahead:
                part_k = i - self.ahead
                ww = bw.next_read()
                for j in range(panel // step):
                    g = part_k * (panel // step) + j
                    tx = tile_slice(xx, (16, step), (0, g))
                    copy(
                        make_tensor_view(a.next_write(), shape=(rows, step)),
                        make_tensor_view(tx, shape=(rows, step)),
                    )
                    copy(b.next_write(), tile_slice(ww, (cols, step), (0, j)))
                    matmul(
                        target,
                        make_tensor_view(a.next_read(), shape=(rows, step)),
                        b.next_read(),
                        init=g == 0,
                    )
        c.next_read()
        copy(tile_slice(y, (6, 64), (0, core)), acc)

    def __call__(self, x: Tensor, w: Tensor, partial: Tensor, latent: Tensor, logits: Tensor):
        lane = 2 * get_block_idx() + get_subblock_id()
        self.reduce(partial, logits, lane)
        self.latent(x, w, latent)


class _Entry:
    def __init__(self):
        self.gate = _GateSplit(128, 32, 1, True)
        self.down_reduce = _DownReduce()

    @host
    def run(self, x: Tensor, wide: Tensor, gate: Tensor, down: Tensor, partial: Tensor, latent: Tensor, logits: Tensor):
        self.gate[24](wide, gate, partial)
        self.down_reduce[24](x, down, partial, latent, logits)


def compile_program():
    entry = _Entry()
    fp = dtypes.float32
    bf = dtypes.bfloat16
    s = dsl.TensorSpec
    return dsl.compile(
        entry.run,
        s((6, 3072), bf),
        s((6, 3072), fp),
        s((512, 3072), fp),
        s((1536, 3072), bf),
        s((72, 512), fp),
        s((6, 1536), bf),
        s((6, 512), fp),
    )
