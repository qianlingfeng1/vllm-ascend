# SPDX-License-Identifier: Apache-2.0
"""In-place accumulation from packed BF16 K panels. Keep the reference reduction and both BF16 roundings."""

import cannbotdsl as dsl
from cann_ops_transformer.ops.attention.quant_mla_prolog.op_dsl.quant_mla_prolog import (
    WKB_WEIGHT_L2_CACHE_CTL,
    accumulator,
    copy,
    copy_plan,
    make_tensor_view,
    ring_buffer,
)
from cannbotdsl import MemLoc, ProfileSpec, Tensor, dtypes, host, jit, kernel, vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.reg import RegLayout
from cannbotdsl.tensor import tile_slice

SETTINGS = {"u2": (384, 128, 2, True, True)}


@kernel(
    profile=ProfileSpec(
        name="hy4_residual_24x128",
        op_type="hy4_residual_24x128",
        inputs=("x", "w", "r"),
        outputs=("y",),
    )
)
class _LatentNZp384d2:
    def __init__(self, panel, step, ahead, bypass, round_first):
        self.panel = panel
        self.step = step
        self.ahead = ahead
        self.l2 = WKB_WEIGHT_L2_CACHE_CTL if bypass else None
        self.round_first = round_first

    @jit
    def epilog(self, total, prior, out):
        with vf(mode="simd"):
            valid = rr.update_mask(64, elem_bits=32)[0]
            # Each AIV owns six complete 64-element row segments.
            # The native BF16 addmm rounds the product before adding.
            for i in range(6):
                off = i * 64
                acc = rr.vload(total, off)
                if dsl.const_expr(self.round_first):
                    rounded = rr.vcast(
                        acc,
                        dtypes.bfloat16,
                        mask=valid,
                        rounding=rr.RoundingMode.RN,
                        reg_layout=RegLayout.ZERO,
                    )
                    lhs = rr.vcast(rounded, dtypes.float32, mask=valid)
                else:
                    lhs = acc
                raw = rr.vload_unpack(prior, off, unpack_mode=rr.UnpackMode.UNPACK2)
                rhs = rr.vcast(raw, dtypes.float32, mask=valid)
                summed = rr.vadd(lhs, rhs, mask=valid)
                bf = rr.vcast(
                    summed,
                    dtypes.bfloat16,
                    mask=valid,
                    rounding=rr.RoundingMode.RN,
                    reg_layout=RegLayout.ZERO,
                )
                rr.vstore_pack(out, off, bf, valid, pack_mode=rr.PackMode.B32_TO_B16)

    def __call__(self, x: Tensor, w: Tensor, r: Tensor, y: Tensor):
        rows = 6
        cols = 128
        k = 1536
        panel = self.panel
        step = self.step
        panels = k // panel
        bf = dtypes.bfloat16
        load = copy_plan(format_transform="nd2nz")
        deliver = copy_plan(split_axis=1)
        ax = ring_buffer(MemLoc.L1, (16, k), bf, depth=1)
        bw = ring_buffer(MemLoc.L1, (1, panel * cols), bf, depth=self.ahead + 1, data_format="nd")
        a = ring_buffer(MemLoc.L0A, (16, step), bf, depth=2)
        b = ring_buffer(MemLoc.L0B, (cols, step), bf, depth=2, data_format="nz")
        c = ring_buffer(MemLoc.L0C, (16, cols), dtypes.float32, depth=1)
        c2v = ring_buffer(MemLoc.UB, (rows, 64), dtypes.float32, depth=1, capacity=(rows, 64), cross_core=True)
        res = ring_buffer(MemLoc.UB, (rows, 64), bf, depth=1, capacity=(rows, 64))
        out = ring_buffer(MemLoc.UB, (rows, 64), bf, depth=1, capacity=(rows, 64))
        core = get_block_idx()
        part = 2 * core + get_subblock_id()
        copy(res.next_write(), tile_slice(r, (rows, 64), (0, part)))
        copy(make_tensor_view(ax.next_write(), shape=(rows, k)), x, plan=load)
        xx = ax.next_read()
        target, acc = accumulator(c, rows, cols)
        for i in range(panels + self.ahead):
            if i < panels:
                copy(
                    bw.next_write(),
                    tile_slice(w, (1, panel * cols), (i * 24 + core, 0)),
                    l2_cache_ctl=self.l2,
                )
            if i >= self.ahead:
                part_k = i - self.ahead
                ww = make_tensor_view(bw.next_read(), shape=(cols, panel), data_format="nz")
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
        copy(c2v.next_write(), acc, plan=deliver)
        self.epilog(c2v.next_read(), res.next_read(), out.next_write())
        copy(tile_slice(y, (rows, 64), (0, part)), out.next_read())


class _Entry:
    def __init__(self, params):
        self.op = _LatentNZp384d2(*params)

    @host
    def run(self, x: Tensor, w: Tensor, r: Tensor, y: Tensor):
        self.op[24](x, w, r, y)


def compile_program():
    key = "u2"
    panel, step, ahead, *_ = SETTINGS[key]
    assert 1536 % panel == panel % step == step % 16 == 0
    assert 2 * (16 * 1536 + 128 * panel * (ahead + 1)) <= 512 * 1024
    assert 2 * 2 * 128 * step <= 64 * 1024
    entry = _Entry(SETTINGS[key])
    bf = dtypes.bfloat16
    s = dsl.TensorSpec
    return dsl.compile(
        entry.run,
        s((6, 1536), bf),
        s((96, 49152), bf),
        s((6, 3072), bf),
        s((6, 3072), bf),
    )
