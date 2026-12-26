"""Study BF16 -> 4/6 NVFP4 -> gate/up MMA, without a global input pack.

One CTA processes a 16-row stripe and up to 256 gate/up columns. The
warps split the quantization of each K64 panel into groups of four rows.
The two exchange buffers allow the previous panel to remain live until
all the consumers have loaded it. The whole variant also keeps the SiTU output on chip for down.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx._frozen_situ import _check_inputs, _input_factors
from rtx.experimental_situ_eden import _alloc
from rtx.kernels.mxfp8_moe_token_reduce import compile_token_reduce
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import Peaks, _warp_max
from rtx.kernels.situ_short_bank import Short, mma, word
from rtx.kernels.situ_short_input import ShortInput


@dataclass(frozen=True)
class Inline(Short):
    padded: int = 128
    whole: bool = False
    compiled: bool = False

    @cute.jit
    def __call__(self, x, args, e: Int32, k: Int32, stream):
        if cutlass.const_expr(self.padded <= 512):
            scan = ShortInput(
                Peaks(
                    self.d,
                    128,
                    self.d,
                    0.5,
                    self.compiled,
                    True,
                    fixed_weight_scale=True,
                    frozen=True,
                ),
                self.padded,
            )
            scan.rows(x, args[0], args[1], self.tokens).launch(
                grid=(self.padded // 4, 1, 1), block=(128, 1, 1), stream=stream
            )
        self.gemm(x, args).launch(
            grid=(e * ((self.slots + 15) // 16) * (4 // min(4, self.warps)), 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def gemm(self, x, args):
        r, partial, b, sb, factor, out, s, ids, inv, down = args[:10]
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        block = cute.arch.block_idx()[0]
        i, t = lane // 4, lane % 4
        stripes = (self.slots + 15) // 16
        stripe = block // (4 // min(4, self.warps)) % stripes
        expert = block // (4 // min(4, self.warps)) // stripes
        col = (block % (4 // min(4, self.warps)) * self.warps + warp) * (
            256 // max(4, self.warps)
        )
        row = expert * 128 + stripe * 16 + i
        token = Int32(-1)
        local = stripe * 16 + lane
        if (lane < 16) & (local < self.slots):
            slot = expert * self.slots + local
            cand = Int32(ids[slot])
            if (cand >= 0) & (cand < self.tokens):
                for rank in cutlass.range_constexpr(self.routes):
                    if inv[cand * self.routes + rank] == slot:
                        token = cand
        a = cute.arch.shuffle_sync(token, i)
        bidx = cute.arch.shuffle_sync(token, i + 8)
        eq0 = r[cutlass.max(a, Int32(0))] if a >= 0 else Float32(0)
        eq1 = r[cutlass.max(bidx, Int32(0))] if bidx >= 0 else Float32(0)
        if cutlass.const_expr(self.padded <= 512):
            high = Int32(0)
            for j in cutlass.range_constexpr(self.padded // 128):
                words = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Int32] * 4,
                    read_only_args=[partial.iterator + j * 128 + 4 * lane],
                )
                for v in cutlass.range_constexpr(4):
                    high = cutlass.max(high, words[v] & 0x7FFFFFFF)
            outer = cute.arch.fmax(
                _warp_max(high).bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
        else:
            outer = partial[0]
        if cutlass.const_expr(not self.whole):  # noqa: SIM102
            if (block == 0) & (warp == 0) & (lane == 0):
                down[0] = Float32(1 / 16)
                down[1] = factor[1]
        slots = 4 // min(4, self.warps)
        panels = max(1, self.warps // 4)
        nt = 8 // panels
        rows = cute.make_rmem_tensor(slots, Int32)
        equal = cute.make_rmem_tensor(slots, Float32)
        for j in cutlass.range_constexpr(slots):
            ix = (warp % 4 + j * self.warps) * 4 + i % 4
            rows[j] = cutlass.max(cute.arch.shuffle_sync(token, ix), Int32(0))
            equal[j] = r[rows[j]]
        tile = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout(2 * panels * 160)
        )
        c = cute.make_rmem_tensor(4 * nt, Float32)
        c.fill(Float32(0))
        for panel in cutlass.range(self.d // (64 * panels), unroll=self.unroll):
            kk = panel * panels + warp // 4
            base = (kk % (2 * panels)) * 160
            for j in cutlass.range_constexpr(slots):
                ix = (warp % 4 + j * self.warps) * 4 + i % 4
                data = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[
                        x.iterator + rows[j] * self.d + kk * 64 + 16 * t + 8 * (i // 4)
                    ],
                )
                values = cute.make_rmem_tensor(8, Float32)
                for v in cutlass.range_constexpr(4):
                    values[2 * v] = (
                        Float32(Uint16(data[v]).bitcast(BFloat16)) / equal[j]
                    )
                    values[2 * v + 1] = (
                        Float32(Uint16(data[v] >> 16).bitcast(BFloat16)) / equal[j]
                    )
                payload, scale = self.encode46(values, outer, False)
                # Paired lanes 16 apart own consecutive 8-element words.
                tile[base + ix * 8 + t * 2 + i // 4] = Uint32(payload)
                sf = Uint32(scale) << (t * 8)
                sf = sf | cute.arch.shuffle_sync_bfly(sf, 1)
                sf = sf | cute.arch.shuffle_sync_bfly(sf, 2)
                if (i < 4) & (t == 0):
                    tile[base + 128 + ix] = sf
            cute.arch.sync_threads()
            for off in cutlass.range_constexpr(panels):
                kk = panel * panels + off
                base = (kk % (2 * panels)) * 160
                a0 = tile[base + i * 8 + t]
                a1 = tile[base + (i + 8) * 8 + t]
                a2 = tile[base + i * 8 + t + 4]
                a3 = tile[base + (i + 8) * 8 + t + 4]
                ax = tile[base + 128 + i + t % 2 * 8]
                for j in cutlass.range_constexpr(nt):
                    w = expert * 256 + col + 8 * j + i
                    pb = b.iterator + w * (self.d // 2) + 32 * kk + t * 4
                    bw = word(
                        sb.iterator + self.scale_offset(w * self.d + 64 * kk, self.d)
                    )
                    res = mma(
                        a0,
                        a1,
                        a2,
                        a3,
                        word(pb),
                        word(pb + 16),
                        c[4 * j],
                        c[4 * j + 1],
                        c[4 * j + 2],
                        c[4 * j + 3],
                        ax,
                        bw,
                    )
                    for v in cutlass.range_constexpr(4):
                        c[4 * j + v] = res[v]
        scale = outer * factor[0]
        if cutlass.const_expr(self.warps <= 4):
            vals = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(8):
                for p in cutlass.range_constexpr(2):
                    sc = scale * (eq0 if cutlass.const_expr(p == 0) else eq1)
                    z, _, _ = self._values(
                        c[4 * j + 2 * p] * sc, c[4 * j + 2 * p + 1] * sc
                    )
                    vals[(j // 4 * 2 + p) * 4 + j % 4] = z
            for p in cutlass.range_constexpr(2):
                bit = 1 << p
                for ix in cutlass.range_constexpr(16):
                    if cutlass.const_expr((ix // 4) & bit == 0):
                        v = vals[ix + bit * 4]
                        if (t & bit) != 0:
                            v = vals[ix]
                        v = cute.arch.shuffle_sync_bfly(v, bit)
                        if (t & bit) != 0:
                            vals[ix] = v
                        else:
                            vals[ix + bit * 4] = v
            at = (row + (t % 2) * 8) * 128 + col // 2 + t // 2 * 16
            self._quant(vals, out, s, at, 128)

        else:
            # Restore each row in shared memory. A pair of lanes 16 apart
            # carries the two consecutive 8-value halves of one 4/6 decision.
            tid = cute.arch.thread_idx()[0]
            smem = cutlass.memory.SmemAllocator()
            act = smem.allocate_tensor(Float32, cute.make_layout(16 * 128))
            for j in cutlass.range_constexpr(nt):
                for p in cutlass.range_constexpr(2):
                    sc = scale * (eq0 if cutlass.const_expr(p == 0) else eq1)
                    z, _, _ = self._values(
                        c[4 * j + 2 * p] * sc, c[4 * j + 2 * p + 1] * sc
                    )
                    ix = i + p * 8
                    act[ix * 128 + ((col // 2 + 4 * j + t) ^ (i * 4))] = z
            cute.arch.sync_threads()
            packed = smem.allocate_tensor(Uint32, cute.make_layout(16 * 16))
            scales = smem.allocate_tensor(Uint32, cute.make_layout(16 * 2))
            if tid < 256:
                ix = tid // 32 * 2 + lane % 16 // 8
                sub = lane % 8
                bits = lane // 16
                offset = sub * 16 + bits * 8
                vals = cute.make_rmem_tensor(8, Float32)
                for j in cutlass.range_constexpr(8):
                    vals[j] = act[ix * 128 + ((offset + j) ^ ((ix % 8) * 4))]
                payload, code = self.encode46(vals, Float32(1 / 16), False)
                if cutlass.const_expr(self.whole):
                    packed[ix * 16 + sub * 2 + bits] = Uint32(payload)
                    sf = Uint32(code) << ((sub % 4) * 8)
                    sf = sf | cute.arch.shuffle_sync_bfly(sf, 1)
                    sf = sf | cute.arch.shuffle_sync_bfly(sf, 2)
                    if (bits == 0) & (sub % 4 == 0):
                        scales[ix * 2 + sub // 4] = sf
                else:
                    at = (expert * 128 + stripe * 16 + ix) * 128 + offset
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[out.iterator + at // 2, payload],
                    )
                    if bits == 0:
                        s[self.scale_offset(at, 128)] = code
            if cutlass.const_expr(self.whole):
                cute.arch.sync_threads()
                wd, sd, dst = args[10:]
                # K=128, exactly two MMA instructions per output fragment.
                for j in cutlass.range_constexpr(self.d // (8 * self.warps)):
                    col_d = 8 * (warp + j * self.warps)
                    w = expert * self.d + col_d + i
                    accum = cute.make_rmem_tensor(4, Float32)
                    accum.fill(Float32(0))
                    for kk in cutlass.range_constexpr(2):
                        pb = wd.iterator + w * 64 + kk * 32 + t * 4
                        pa = i * 16 + kk * 8 + t
                        z = mma(
                            packed[pa],
                            packed[pa + 128],
                            packed[pa + 4],
                            packed[pa + 132],
                            word(pb),
                            word(pb + 16),
                            accum[0],
                            accum[1],
                            accum[2],
                            accum[3],
                            scales[(i + t % 2 * 8) * 2 + kk],
                            word(
                                sd.iterator + self.scale_offset(w * 128 + kk * 64, 128)
                            ),
                        )
                        for jx in cutlass.range_constexpr(4):
                            accum[jx] = z[jx]
                    for p in cutlass.range_constexpr(2):
                        at = (
                            ((expert * stripes + stripe) * 16 + i + p * 8) * self.d
                            + col_d
                            + t * 2
                        )
                        sc = Float32(1 / 16) * factor[1]
                        pair = nvvm.inline_ptx_hl(
                            "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                            write_only_types=[Uint32],
                            read_only_args=[accum[p * 2] * sc, accum[p * 2 + 1] * sc],
                        )
                        nvvm.inline_ptx_hl(
                            "st.global.u32 [{$r0}], {$r1};",
                            read_only_args=[dst.iterator + at, pair],
                        )


def run(bank, x, ids, v, inv, warps, unroll, compiled=False, whole=False):
    e, c = ids.shape
    n, d = x.shape
    routes = inv.shape[1]
    _check_inputs(x, ids, v, inv, bank.e, bank.d, bank.outer.device, bank.h)
    if (
        warps not in (1, 2, 4, 8, 16)
        or whole
        and warps < 8
        or d % (64 * max(1, warps // 4))
        or unroll not in (1, 2, 4)
        or (c > 48 and not whole)
        or (n > 512 and n % 128 != 0)
        or d > 1024
        or x.data_ptr() % 16
        or bank.h != 128
        or bank.panel
        or routes > 8
        or not bank.square_weights
    ):
        raise ValueError("Expected aligned frozen H128 short expert inputs")
    padded = (n + 127) // 128 * 128
    stride = (c + 15) // 16 * 16
    if n > 512:
        r, partial = _input_factors(x, bank.outer, compiled)
    else:
        r = x.new_empty(padded, dtype=torch.float32)
        partial = torch.empty_like(r)
    f = r.new_empty(2)
    tmp = x.new_empty((e * stride, d))
    q, s = (bank.g, bank.sg) if whole else _alloc(x, e * 128, 128)
    op = Inline(d, True, 8, warps, c, routes, n, unroll, padded, whole, compiled)
    launch(
        op,
        e,
        d,
        x,
        r,
        partial,
        bank.g,
        bank.sg,
        bank.outer,
        q,
        s,
        ids,
        inv,
        f,
        *((bank.b, bank.sb, tmp) if whole else ()),
    )
    out = x.new_empty((n, d), dtype=torch.float32)
    if not whole:
        launch(
            Short(d, False, 4, 4, slots=stride if stride > 16 else 0),
            e,
            d,
            q,
            bank.b,
            s,
            bank.sb,
            f,
            r,
            tmp,
            s,
            ids,
            inv,
        )
    compile_token_reduce(n, d, e, c, routes, 128, "combine", stride)(
        tmp, ids, inv, v, tmp, out, v
    )
    return out
