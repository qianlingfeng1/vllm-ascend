#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU verification of a 28-core compiler-managed MXFP4 down projection (MC2 counts). No device path."""

import os

if (
    os.nice(0) != 19
    or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != ""
    or os.environ.get("OMP_NUM_THREADS") != "2"
):
    raise RuntimeError("installer only supports isolated CPU compilation")

import cannbotdsl as d
import torch
from private_qa import (
    _QaScaleTransfer,
    accumulator,
    buffer,
    copy,
    copy_plan,
    make_tensor_view,
    ring_buffer,
)
from cannbotdsl import MemLoc as Mem
from cannbotdsl import Tensor, host, jit, kernel, vf
from cannbotdsl import dtypes as dt
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.tensor import tile_slice


@kernel
class _T64F(_QaScaleTransfer):
    def __init__(self):
        self.bm = 32
        self.columns = 64
        self.nz = True

    @jit
    def expand(self, src, dst):
        with vf(mode="simd"):
            # For each packed byte, get both FP8 bytes by register lookup.
            # Lane j synthesizes the table entries for bytes 2*j and 2*j+1.
            full = rr.update_mask(128, elem_bits=16)[0]
            j = rr.vreinterpret(rr.varange(0, dt.int16), dt.uint16)
            a = rr.vbitwise_and(j, rr.vdups(3, dt.uint16), mask=full)
            lo = rr.vadds(rr.vmuls(a, 2056, mask=full), 1024, mask=full)
            lo_negative = rr.vbitwise_and(j, rr.vdups(4, dt.uint16), mask=full)
            lo_signed = rr.vbitwise_or(lo, rr.vmuls(lo_negative, 8224, mask=full), mask=full)
            low = rr.vreinterpret_lanes(lo_signed, dt.uint8)
            b = rr.vbitwise_and(rr.vshr(j, 3, mask=full), rr.vdups(7, dt.uint16), mask=full)
            h0 = rr.vmuls(b, 1028, mask=full)
            hi_negative = rr.vbitwise_and(j, rr.vdups(64, dt.uint16), mask=full)
            hi_signed = rr.vbitwise_or(h0, rr.vmuls(hi_negative, 514, mask=full), mask=full)
            high = rr.vreinterpret_lanes(hi_signed, dt.uint8)
            for i in range(96):
                idx = rr.vload(src, i * 256)
                even = rr.vgather_reg(low, idx)
                odd = rr.vgather_reg(high, idx)
                rr.vstore_interleave(dst, i * 512, even, odd)

    def __call__(
        self, x: Tensor, w: Tensor, xs: Tensor, ws: Tensor, t64f_table: Tensor, groups: Tensor, y: Tensor
    ):
        n = 1536
        k = 1536
        step = 512
        core = get_block_idx()
        lane = get_subblock_id()
        fp = dt.float8_e4m3fn
        ms = dt.float8_e8m0
        raw = ring_buffer(Mem.UB, (1, 24576), dt.uint8, depth=3)
        out = ring_buffer(Mem.UB, (32, k), fp, depth=3, data_format="nz")
        ax = ring_buffer(Mem.L1, (32, k), fp, depth=3)
        bw = ring_buffer(Mem.L1, (64, k), fp, depth=3, cross_core=True, data_format="nz")
        sx = ring_buffer(Mem.L1, (32, 48), ms, depth=3, data_format="zn")
        sw = ring_buffer(Mem.L1, (48, 64), ms, depth=3, data_format="nz", raw_bytes=True)
        a = ring_buffer(Mem.L0A, (32, step), fp, depth=2)
        b = ring_buffer(Mem.L0B, (64, step), fp, depth=2, data_format="nz")
        c = ring_buffer(Mem.L0C, (32, 64), dt.float32, depth=2)
        read = copy_plan(format_transform="nd2nz")
        sae = copy_plan(format_transform="mx_scale_and")
        sbe = copy_plan(format_transform="mx_scale_bdn")
        split = copy_plan(split_axis=0)
        start = 0
        live = 0
        for expert in range(128):
            rows = groups[expert]
            end = start + rows
            if rows > 0:
                # Every live expert has 24 disjoint 64-column panels. Schedule the
                # flattened sequence cyclically on 28 AICs and their paired AIVs.
                # Columns rotate by -24 mod 28 = 4. Empty experts never load panels.
                column = (core + 4 * live) % 28
                if column < 24 and rows <= 24 and start >= 0 and end <= 384:
                    tile = expert * 24 + column
                    copy(raw.next_write(), tile_slice(w, (1, 24576), (tile * 2 + lane, 0)), l2_cache_ctl=4)
                    dest, acc = accumulator(c, rows, 64)
                    sca, scb = self.load_scales(
                        xs[start:end, None, None], ws, sx, sw, sae, sbe, 128 * n, k, rows, 0, tile
                    )
                    copy(
                        make_tensor_view(ax.next_write(), shape=(rows, k)), x[start:end, None], plan=read
                    )
                    self.expand(
                        raw.next_read(),
                        make_tensor_view(
                            out.next_write(), shape=(32, 1536), dtype=dt.uint8, data_format="nd"
                        ),
                    )
                    copy(bw.next_write(), out.next_read(), plan=split, part_id=lane)
                    xa = make_tensor_view(ax.next_read(), shape=(rows, k))
                    wb = bw.next_read()
                    for i in range(3):
                        tx = tile_slice(xa, (32, step), (0, i))
                        copy(
                            make_tensor_view(a.next_write(), shape=(rows, step)),
                            make_tensor_view(tx, shape=(rows, step)),
                            mx_scale=tile_slice(sca, (32, step // 32), (0, i)),
                        )
                        copy(
                            b.next_write(),
                            tile_slice(wb, (64, step), (0, i)),
                            mx_scale=tile_slice(scb, (step // 32, 64), (i, 0)),
                        )
                        matmul(
                            dest,
                            make_tensor_view(a.next_read(), shape=(rows, step)),
                            b.next_read(),
                            init=i == 0,
                            mx_mode=True,
                        )
                    c.next_read()
                    target = tile_slice(y[start:end, None], (32, 64), (0, column))
                    valid = make_tensor_view(acc, shape=target.shape, physical_layout=acc.physical_layout)
                    mem_copy(target, valid.convert(dt.bfloat16, scale=64.0))
                live += 1
            start = end


class Entry:
    def __init__(self):
        self.op = _T64F()

    @host
    def run_t64f(self, x: Tensor, w: Tensor, xs: Tensor, ws: Tensor, t64f_table: Tensor, groups: Tensor, y: Tensor):
        self.op[28](x, w, xs, ws, t64f_table, groups, y)


if __name__ == "__main__":
    assert not torch.npu.is_initialized()
    e = Entry()
    s = d.TensorSpec
    program = d.compile(
        e.run_t64f,
        s((384, 1536), dt.float8_e4m3fn),
        s((6144, 24576), dt.uint8),
        s((384, 24, 2), dt.float8_e8m0),
        s((128 * 96, 24, 16, 2), dt.uint8),
        s((512,), dt.uint8),
        s((128,), dt.int64),
        s((384, 1536), dt.bfloat16),
    )
    print("GMM28", program.contract_digest, "npu_initialized", torch.npu.is_initialized())
    assert not torch.npu.is_initialized()
    program.save("t64f.so")
