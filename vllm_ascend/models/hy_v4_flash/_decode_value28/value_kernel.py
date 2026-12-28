# SPDX-License-Identifier: Apache-2.0
"""9572 Q6 V/O. One O panel per AIC, 24 × 112 + 4 × 96 output columns."""

from functools import lru_cache
import cannbotdsl as dsl
from cannbotdsl import MemLoc, ProfileSpec, Tensor, dtypes, host, jit, kernel, vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.reg import RegLayout
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.sync import onchip_rewind
from cannbotdsl.tensor import tile_slice
from cann_ops_transformer.ops.attention.quant_mla_prolog.op_dsl.quant_mla_prolog import (
    accumulator,
    buffer,
    copy,
    copy_plan,
    make_tensor_view,
    mix_join,
    quantize_cast,
    ring_buffer,
    WKB_WEIGHT_L2_CACHE_CTL,
)


SETTINGS = {"vo28": (2, 2, 1024, True)}


class _PairGate:
    def __init__(self, rows, masked, fast):
        self.rows = rows
        self.masked = masked
        self.fast = fast

    @jit
    def convert(self, accum, g_ub, slots, q_ub, s_ub, scratch, witness, product):
        with vf(mode="simd"):
            all_lanes = rr.update_mask(64, elem_bits=32)[0]
            low = rr.update_mask(32, elem_bits=32)[0]
            high = rr.vges(rr.varange(0, dtypes.int32), 32, mask=all_lanes)
            four = rr.update_mask(4, elem_bits=32)[0]
            zero = rr.vdups(0.0, dtypes.float32, mask=all_lanes)
            sign = rr.vdups(2147483648, dtypes.uint32, mask=all_lanes)
            ff = rr.vdups(255, dtypes.uint32, mask=all_lanes)
            inv_base = rr.vdups(254, dtypes.int32, mask=all_lanes)
            for row in range(self.rows):
                if dsl.const_expr(self.masked):
                    top = rr.vreinterpret(rr.vload_broadcast(slots, 2 * row + 1), dtypes.int32)
                    live = rr.vges(top, 0, mask=all_lanes)
                for pair in range(2):
                    offset = row * 128 + pair * 64
                    z_bf = rr.vcast(
                        rr.vload(accum, offset),
                        dtypes.bfloat16,
                        mask=all_lanes,
                        rounding=rr.RoundingMode.RN,
                        reg_layout=RegLayout.ZERO,
                    )
                    z = rr.vcast(z_bf, dtypes.float32, mask=all_lanes)
                    if dsl.const_expr(self.masked):
                        z = rr.vselect(z, zero, cond_mask=live)
                    gate_bf = rr.vload_unpack(g_ub, offset, unpack_mode=rr.UnpackMode.UNPACK2)
                    gate = rr.vcast(gate_bf, dtypes.float32, mask=all_lanes)
                    raw = rr.vmul(z, gate, mask=all_lanes)
                    p_bf = rr.vcast(
                        raw, dtypes.bfloat16, mask=all_lanes, rounding=rr.RoundingMode.RN, reg_layout=RegLayout.ZERO
                    )
                    p = rr.vcast(p_bf, dtypes.float32, mask=all_lanes)
                    bits = rr.vreinterpret(p, dtypes.uint32)
                    fields = rr.vreinterpret(
                        rr.vbitwise_and(rr.vshr(bits, 23, mask=all_lanes), ff, mask=all_lanes), dtypes.int32
                    )
                    mx0 = rr.vreduce_max(fields, mask=low)
                    mx1 = rr.vreduce_max(fields, mask=high)
                    rr.vstore_first(scratch, row * 64 + 2 * pair, rr.vreinterpret(mx0, dtypes.uint32))
                    rr.vstore_first(scratch, row * 64 + 2 * pair + 1, rr.vreinterpret(mx1, dtypes.uint32))
                    peak = rr.vselect(rr.vdup(mx0, mask=all_lanes), rr.vdup(mx1, mask=all_lanes), cond_mask=low)
                    code = rr.vmaxs(rr.vadds(peak, -8, mask=all_lanes), 0, mask=all_lanes)
                    exponent = rr.vsub(inv_base, code, mask=all_lanes)
                    inverse = rr.vreinterpret(rr.vshl(exponent, 23, mask=all_lanes), dtypes.float32)
                    signed_zero = rr.vreinterpret(rr.vbitwise_and(bits, sign, mask=all_lanes), dtypes.float32)
                    y = rr.vselect(
                        signed_zero, rr.vmul(p, inverse, mask=all_lanes), cond_mask=rr.veqs(code, 0, mask=all_lanes)
                    )
                    y = rr.vselect(zero, y, cond_mask=rr.veqs(peak, 255, mask=all_lanes))
                    if dsl.const_expr(self.fast):
                        # Groups containing a nonfinite value were zeroed above.
                        q = rr.vcast(
                            y,
                            dtypes.float8_e4m3fn,
                            mask=all_lanes,
                            rounding=rr.RoundingMode.RN,
                            saturate=True,
                            reg_layout=RegLayout.ZERO,
                        )
                    else:
                        q = quantize_cast(y, all_lanes, False, mx_group=True)
                    rr.vstore_pack(q_ub, offset, q, all_lanes, pack_mode=rr.PackMode.B32_TO_B8)
            rr.vmem_bar("vst_vld")
            for row in range(self.rows):
                peaks = rr.vreinterpret(rr.vload(scratch, row * 64), dtypes.int32)
                codes = rr.vmaxs(rr.vadds(peaks, -8, mask=four), 0, mask=four)
                codes = rr.vselect(peaks, codes, cond_mask=rr.veqs(peaks, 255, mask=four))
                rr.vstore_pack(
                    s_ub, row * 32, rr.vreinterpret(codes, dtypes.uint32), four, pack_mode=rr.PackMode.B32_TO_B8
                )


class _StripedO:
    def __init__(self, distance, depth):
        self.ahead = distance
        self.panel = depth

    @jit
    def run(self, x: Tensor, w: Tensor, xs: Tensor, y: Tensor):
        step = 256
        panel = self.panel
        count = self.ahead + 1
        rows = x.shape[0]
        k = x.shape[1]
        fp8 = dtypes.float8_e4m3fn
        ms = dtypes.float8_e8m0
        ax = ring_buffer(MemLoc.L1, (16, panel), fp8, data_format="nz", depth=count)
        bw = ring_buffer(MemLoc.L1, (1, (112 * panel + 112 * panel // 32)), dtypes.uint8, data_format="nd", depth=count)
        a = ring_buffer(MemLoc.L0A, (16, step), fp8, data_format="nz", depth=2)
        b = ring_buffer(MemLoc.L0B, (112, step), fp8, data_format="nz", depth=2)
        c = ring_buffer(MemLoc.L0C, (16, 112), dtypes.float32, depth=1)
        sx = ring_buffer(MemLoc.L1, (16, 512), ms, data_format="zn", depth=1)
        ae = copy_plan(format_transform="nd2nz")
        se = copy_plan(format_transform="mx_scale_and")
        tile = get_block_idx()
        target, acc = accumulator(c, rows, 112)
        copy(
            make_tensor_view(sx.next_write(), shape=(rows, k // 32)),
            tile_slice(xs, dsl.make_tiler((16, k // 64, 2), alignment=(16, 2, 2)), (0, 0, 0)),
            plan=se,
        )
        sx1 = make_tensor_view(sx.next_read(), shape=(rows, k // 32))
        for nxt in range(k // panel + self.ahead):
            if nxt < k // panel:
                row = nxt * 28 + tile
                copy(
                    bw.next_write(),
                    tile_slice(w, (1, (112 * panel + 112 * panel // 32)), (row, 0)),
                    l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                )
                copy(
                    make_tensor_view(ax.next_write(), shape=(rows, panel)),
                    tile_slice(x, (16, panel), (0, nxt)),
                    plan=ae,
                )
            if nxt >= self.ahead:
                local_x = ax.next_read()
                slab = bw.next_read()
                local_w = make_tensor_view(slab, shape=(112, panel), dtype=fp8, data_format="nz")
                local_s = make_tensor_view(
                    slab, shape=(panel // 32, 112), dtype=ms, offset=panel * 112, data_format="nz"
                )
                for i in range(panel // step):
                    group = (nxt - self.ahead) * (panel // step) + i
                    tx = tile_slice(local_x, (16, step), (0, i))
                    tw = tile_slice(local_w, (112, step), (0, i))
                    copy(
                        make_tensor_view(a.next_write(), shape=(rows, step)),
                        make_tensor_view(tx, shape=(rows, step)),
                        mx_scale=tile_slice(sx1, (16, step // 32), (0, group)),
                    )
                    copy(b.next_write(), tw, mx_scale=tile_slice(local_s, (step // 32, 112), (i, 0)))
                    matmul(
                        target,
                        make_tensor_view(a.next_read(), shape=(rows, step)),
                        b.next_read(),
                        init=group == 0,
                        mx_mode=True,
                    )
        c.next_read()
        if tile < 24:
            copy(tile_slice(y, (16, 112), (0, tile)), acc)
        else:
            # 24*112 == 28*96. The last four tiles have one padded MX block.
            copy(tile_slice(y, (16, 96), (0, tile + 4)), make_tensor_view(acc, shape=(rows, 96)))


@kernel(
    profile=ProfileSpec(
        name="hy4_value_9572", op_type="hy4_value_9572", inputs=("x", "w", "g", "slots", "wo"), outputs=("q", "s", "y")
    )
)
class _Striped:
    def __init__(self, rows, masked, ahead, dist, panel, cache):
        self.rows = rows
        self.masked = masked
        self.ahead = ahead
        self.vl2 = WKB_WEIGHT_L2_CACHE_CTL if cache else None
        self.quant = _PairGate(rows, masked, False)
        self.linear = _StripedO(dist, panel)

    def __call__(self, x: Tensor, w: Tensor, g: Tensor, slots: Tensor, wo: Tensor, q: Tensor, s: Tensor, y: Tensor):
        n = self.rows
        h = g.shape[1] // 256
        buffers = self.ahead + 1
        bf = dtypes.bfloat16
        load = copy_plan(format_transform="nd2nz")
        split = copy_plan(split_axis=1)
        al = ring_buffer(MemLoc.L1, (16, 128), bf, depth=buffers)
        bl = ring_buffer(MemLoc.L1, (1, 32768), bf, data_format="nd", depth=buffers)
        a = ring_buffer(MemLoc.L0A, (16, 64), bf, depth=2)
        b = ring_buffer(MemLoc.L0B, (64, 256), bf, data_format="zn", depth=2)
        c = ring_buffer(MemLoc.L0C, (16, 256), dtypes.float32, depth=2)
        c2v = ring_buffer(MemLoc.UB, (n, 128), dtypes.float32, depth=2, capacity=(n + 1, 128), cross_core=True)
        gates = ring_buffer(MemLoc.UB, (n, 128), bf, depth=2, capacity=(n + 1, 128))
        live = buffer(MemLoc.UB, (2 * n,), dtypes.int32, capacity=(32,))
        qbuf = ring_buffer(MemLoc.UB, (n, 128), dtypes.float8_e4m3fn, depth=2)
        sbuf = ring_buffer(MemLoc.UB, (n, 4), dtypes.uint8, depth=2, capacity=(n, 32))
        scratch = buffer(MemLoc.UB, (n * 64,), dtypes.uint32)
        dummy = buffer(MemLoc.UB, (1,), bf)
        if dsl.const_expr(self.masked):
            copy(live, slots)
        vec = get_subblock_id()
        core = get_block_idx()
        cores = get_block_num()
        total = (h + cores - 1 - core) // cores * 4
        target, acc = accumulator(c, n, 256)
        for i in range(total + self.ahead):
            if i < total:
                head = core + (i // 4) * cores
                part = i % 4
                source = head * 4 + part
                copy(bl.next_write(), tile_slice(w, (1, 32768), (source, 0)), l2_cache_ctl=self.vl2)
                if dsl.const_expr(self.masked):
                    piece = tile_slice(x, (n, 128), (head, part))
                else:
                    piece = tile_slice(x, (n, 128), (0, source))
                copy(make_tensor_view(al.next_write(), shape=(n, 128)), piece, plan=load)
                if part == 0:
                    copy(gates.next_write(), tile_slice(g, (n, 128), (0, 2 * head + vec)))
            if i >= self.ahead:
                current = i - self.ahead
                panel = current % 4
                aa = al.next_read()
                bb = make_tensor_view(bl.next_read(), shape=(128, 256), data_format="nz")
                for j in range(2):
                    copy(
                        make_tensor_view(a.next_write(), shape=(n, 64)),
                        make_tensor_view(tile_slice(aa, (16, 64), (0, j)), shape=(n, 64)),
                    )
                    copy(b.next_write(), tile_slice(bb, (64, 256), (j, 0)), transpose=True)
                    matmul(
                        target,
                        make_tensor_view(a.next_read(), shape=(n, 64)),
                        b.next_read(),
                        init=(panel == 0 and j == 0),
                    )
                if panel == 3:
                    out_head = core + (current // 4) * cores
                    out_tile = 2 * out_head + vec
                    c.next_read()
                    copy(c2v.next_write(), acc, plan=split)
                    self.quant.convert(
                        c2v.next_read(),
                        gates.next_read(),
                        live,
                        qbuf.next_write(),
                        sbuf.next_write(),
                        scratch,
                        dummy,
                        dummy,
                    )
                    copy(tile_slice(q, (n, 128), (0, out_tile)), qbuf.next_read())
                    copy(tile_slice(s, (n, 4), (0, out_tile)), sbuf.next_read())
        mix_join()
        onchip_rewind(reset_sync_id=True)
        scale = make_tensor_view(s, dtype=dtypes.float8_e8m0, shape=(n, h * 4, 2))
        self.linear.run(q, wo, scale, y)


class _Entry:
    def __init__(self, n, masked, settings):
        self.op = _Striped(n, masked, *settings)

    @host
    def run(self, x: Tensor, w: Tensor, g: Tensor, slots: Tensor, wo: Tensor, q: Tensor, s: Tensor, y: Tensor):
        self.op[28](x, w, g, slots, wo, q, s, y)


@lru_cache(None)
def program(n, masked, name):
    assert n == 6 and name in SETTINGS
    spec = dsl.TensorSpec
    bf = dtypes.bfloat16
    u = dtypes.uint8
    width = 16384 if masked else 8192
    h = width // 256
    x = spec((h * n, 512), bf) if masked else spec((n, h * 512), bf)
    panel = SETTINGS[name][2]
    entry = _Entry(n, masked, SETTINGS[name])
    return dsl.compile(
        entry.run,
        x,
        spec((h * 4, 32768), bf),
        spec((n, width), bf),
        spec((2 * n,), dtypes.int32),
        spec(((width // panel) * 28, 112 * panel + 112 * panel // 32), u),
        spec((n, width), dtypes.float8_e4m3fn),
        spec((n, h * 8), u),
        spec((n, 3072), bf),
    )
