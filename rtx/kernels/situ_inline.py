"""Frozen H128 SiTU. Each CTA consumes BF16 rows and writes BF16 slots.

Gate/up spans all 256 columns so the down product never reads global hidden
storage. Each K64 panel needs four warps to encode 16 rows. The mainloop
tiles this work independently of the number of warps consuming the panel.
"""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .nvfp4_mlp import NVFP4SiTUKernel
from .situ_eden import Codec
from .situ_eden_peaks import Peaks, _warp_max
from .situ_short_bank import mma, word
from .situ_short_input import ShortInput


@dataclass(frozen=True)
class InlineSiTU(Codec):
    d: int
    tokens: int
    routes: int
    slots: int
    compiled: bool
    rows: int
    tile_k: int
    warps: int
    stages: int
    beta = 4.0
    linear_beta = 25.0
    _values = NVFP4SiTUKernel._values
    _tanh = NVFP4SiTUKernel._tanh

    @property
    def padded(self):
        return (self.tokens + 127) // 128 * 128

    @cute.jit
    def __call__(self, x, args, e: Int32, d: Int32, stream):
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
            grid=(e * ((self.slots + self.rows - 1) // self.rows), 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def prepare(self, x, tile, panel, token, r, outer):
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        i, t = lane // 4, lane % 4
        panels = self.tile_k // 64
        jobs = self.rows // 4 * panels
        for group in cutlass.range_constexpr((jobs + self.warps - 1) // self.warps):
            job = group * self.warps + warp
            if job < jobs:
                # One warp gets four rows of one panel. Paired lanes
                # 16 apart hold consecutive halves of one scale group.
                ix = job % 4 * 4 + i % 4
                src = cute.arch.shuffle_sync(token, job // (4 * panels) * 16 + ix)
                row = cutlass.max(src, Int32(0))
                kk = panel * panels + job // 4 % panels
                data = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[
                        x.iterator + row * self.d + kk * 64 + 16 * t + 8 * (i // 4)
                    ],
                )
                eq = r[row]
                values = cute.make_rmem_tensor(8, Float32)
                for v in cutlass.range_constexpr(4):
                    values[2 * v] = Float32(Uint16(data[v]).bitcast(BFloat16)) / eq
                    values[2 * v + 1] = (
                        Float32(Uint16(data[v] >> 16).bitcast(BFloat16)) / eq
                    )
                payload, scale = self.encode46(values, outer, False)
                base = ((panel % self.stages) * (jobs // 4) + job // 4) * 144
                tile[base + ix * 8 + t * 2 + i // 4] = Uint32(payload)
                sf = Uint32(scale) << (t * 8)
                sf = sf | cute.arch.shuffle_sync_bfly(sf, 1)
                sf = sf | cute.arch.shuffle_sync_bfly(sf, 2)
                if (i < 4) & (t == 0):
                    tile[base + 128 + ix] = sf

    @cute.jit
    def consume(self, tile, panel, expert, b, sb, c):
        lane = cute.arch.lane_idx()
        i, t = lane // 4, lane % 4
        panels = self.tile_k // 64
        stripes = self.rows // 16
        nt = 32 // self.warps
        col = cute.arch.warp_idx() * nt * 8
        for off in cutlass.range_constexpr(panels):
            kk = panel * panels + off
            for j in cutlass.range_constexpr(nt):
                w = expert * 256 + col + 8 * j + i
                pb = b.iterator + w * (self.d // 2) + 32 * kk + t * 4
                bw = word(sb.iterator + self.scale_offset(w * self.d + 64 * kk, self.d))
                b0, b1 = word(pb), word(pb + 16)
                for stripe in cutlass.range_constexpr(stripes):
                    base = (
                        ((panel % self.stages) * stripes + stripe) * panels + off
                    ) * 144
                    p = base + i * 8 + t
                    at = 4 * (stripe * nt + j)
                    res = mma(
                        tile[p],
                        tile[p + 64],
                        tile[p + 4],
                        tile[p + 68],
                        b0,
                        b1,
                        c[at],
                        c[at + 1],
                        c[at + 2],
                        c[at + 3],
                        tile[base + 128 + i + t % 2 * 8],
                        bw,
                    )
                    for v in cutlass.range_constexpr(4):
                        c[at + v] = res[v]

    @cute.kernel
    def gemm(self, x, args):
        r, partial, b, sb, factor, ids, inv, wd, sd, dst = args
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        block = cute.arch.block_idx()[0]
        count = (self.slots + self.rows - 1) // self.rows
        start = block % count * self.rows
        expert = block // count
        token = Int32(-1)
        local = start + lane
        if (lane < self.rows) & (local < self.slots):
            slot = expert * self.slots + local
            cand = Int32(ids[slot])
            if (Int32(0) <= cand) & (cand < self.tokens):
                for rank in cutlass.range_constexpr(self.routes):
                    if inv[cand * self.routes + rank] == slot:
                        token = cand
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
        nt = 32 // self.warps
        stripes = self.rows // 16
        smem = cutlass.memory.SmemAllocator()
        tile = smem.allocate_tensor(
            Uint32, cute.make_layout(self.stages * stripes * (self.tile_k // 64) * 144)
        )
        c = cute.make_rmem_tensor(4 * nt * stripes, Float32)
        c.fill(Float32(0))
        # A single buffer needs a second barrier before reuse. For three
        # buffers the producer stays one panel ahead without overwriting
        # the previous panel until all warps reach the common barrier.
        loops = self.d // self.tile_k
        if cutlass.const_expr(self.stages == 3):
            self.prepare(x, tile, Int32(0), token, r, outer)
        for panel in cutlass.range(loops, unroll=min(loops, 4)):
            if cutlass.const_expr(self.stages == 3):
                if panel + 1 < loops:
                    self.prepare(x, tile, panel + 1, token, r, outer)
            else:
                self.prepare(x, tile, panel, token, r, outer)
            cute.arch.sync_threads()
            self.consume(tile, panel, expert, b, sb, c)
            if cutlass.const_expr(self.stages == 1):
                cute.arch.sync_threads()
        act = smem.allocate_tensor(Float32, cute.make_layout(self.rows * 128))
        packed = smem.allocate_tensor(Uint32, cute.make_layout(self.rows * 16))
        scales = smem.allocate_tensor(Uint32, cute.make_layout(self.rows * 2))
        i, t = lane // 4, lane % 4
        scale = outer * factor[0]
        for stripe in cutlass.range_constexpr(stripes):
            for p in cutlass.range_constexpr(2):
                ix = stripe * 16 + i + p * 8
                src = cute.arch.shuffle_sync(token, ix)
                eq = r[cutlass.max(src, Int32(0))] if src >= 0 else Float32(0)
                for j in cutlass.range_constexpr(nt):
                    pos = 4 * (stripe * nt + j) + 2 * p
                    sc = scale * eq
                    z, _, _ = self._values(c[pos] * sc, c[pos + 1] * sc)
                    act[ix * 128 + ((warp * nt * 4 + 4 * j + t) ^ (i * 4))] = z
        cute.arch.sync_threads()
        for stripe in cutlass.range_constexpr(stripes):
            if warp < 8:
                ix = stripe * 16 + warp * 2 + lane % 16 // 8
                sub = lane % 8
                bits = lane // 16
                offset = sub * 16 + bits * 8
                vals = cute.make_rmem_tensor(8, Float32)
                for j in cutlass.range_constexpr(8):
                    vals[j] = act[ix * 128 + ((offset + j) ^ ((ix % 8) * 4))]
                payload, code = self.encode46(vals, Float32(1 / 16), False)
                packed[ix * 16 + sub * 2 + bits] = Uint32(payload)
                sf = Uint32(code) << ((sub % 4) * 8)
                sf = sf | cute.arch.shuffle_sync_bfly(sf, 1)
                sf = sf | cute.arch.shuffle_sync_bfly(sf, 2)
                if (bits == 0) & (sub % 4 == 0):
                    scales[ix * 2 + sub // 4] = sf
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(self.d // (8 * self.warps)):
            col_d = 8 * (warp + j * self.warps)
            w = expert * self.d + col_d + i
            for stripe in cutlass.range_constexpr(stripes):
                accum = cute.make_rmem_tensor(4, Float32)
                accum.fill(Float32(0))
                for kk in cutlass.range_constexpr(2):
                    pb = wd.iterator + w * 64 + kk * 32 + t * 4
                    row = stripe * 16 + i
                    pa = row * 16 + kk * 8 + t
                    out = mma(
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
                        scales[(row + t % 2 * 8) * 2 + kk],
                        word(sd.iterator + self.scale_offset(w * 128 + kk * 64, 128)),
                    )
                    for v in cutlass.range_constexpr(4):
                        accum[v] = out[v]
                for p in cutlass.range_constexpr(2):
                    at = (
                        (block * self.rows + stripe * 16 + i + p * 8) * self.d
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


@dataclass(frozen=True)
class SharedScan(InlineSiTU):
    """Read row equalizers from the shared expert and quantize BF16 inside the CTA."""

    @cute.jit
    def __call__(self, x, args, e: Int32, d: Int32, stream):
        self.gemm(x, args).launch(
            grid=(e * ((self.slots + 15) // 16), 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )


@dataclass(frozen=True)
class SharedPack(InlineSiTU):
    """Load native packed token rows once for all consumer warps of an M16 CTA."""

    @cute.jit
    def __call__(self, q, args, e: Int32, d: Int32, stream):
        self.gemm((q, args[0]), args[1:]).launch(
            grid=(e * ((self.slots + 15) // 16), 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def prepare(self, x, tile, panel, token, r, outer):
        q, s = x
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        panels = self.tile_k // 64
        for g in cutlass.range_constexpr((4 * panels + self.warps - 1) // self.warps):
            job = warp + g * self.warps
            if job < 4 * panels:
                ix = job % 4 * 4 + lane // 8
                row = cutlass.max(cute.arch.shuffle_sync(token, ix), Int32(0))
                kk = panel * panels + job // 4
                base = ((panel % self.stages) * panels + job // 4) * 144
                payload = word(
                    q.iterator + row * (self.d // 2) + kk * 32 + 4 * (lane % 8)
                )
                tile[base + ix * 8 + lane % 8] = payload
                if lane % 8 == 0:
                    tile[base + 128 + ix] = word(
                        s.iterator + self.scale_offset(row * self.d + kk * 64, self.d)
                    )
