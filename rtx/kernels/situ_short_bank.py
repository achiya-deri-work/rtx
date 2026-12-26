"""Small-M frozen NVFP4 H128 expert products, reusing the native snapshot.

One warp owns one 16-row stripe x (8 * tiles) columns. For lane 4*i+t and K64
  A = (i, i+8) x (8*t, 8*t+32) in K-major register order
  B = i x (8*t, 8*t+32), C = (i,i+8) x (2*t,2*t+1)
  scale A row i+8*(t%2), scale B row i, 4 bytes per K64.
Each lane reads global data into private registers. The gate exchanges
values via warp shuffles only. No shared memory or CTA barriers.
"""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .nvfp4_mlp import NVFP4SiTUKernel
from .situ_eden import Codec, RegisterGate


@cute.jit
def word(ptr):
    return nvvm.inline_ptx_hl(
        "ld.global.b32 {$w0}, [{$r0}];", write_only_types=[Uint32], read_only_args=[ptr]
    )


@cute.jit
def mma(a0, a1, a2, a3, b0, b1, x0, x1, x2, x3, sa, sb):
    return nvvm.inline_ptx_hl(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{ {$w0}, {$w1}, {$w2}, {$w3} }, { {$r0}, {$r1}, {$r2}, {$r3} }, "
        "{ {$r4}, {$r5} }, { {$r6}, {$r7}, {$r8}, {$r9} }, "
        "{ {$r10} }, { 0, 0 }, { {$r11} }, { 0, 0 };",
        write_only_types=[Float32] * 4,
        read_only_args=[a0, a1, a2, a3, b0, b1, x0, x1, x2, x3, sa, sb],
    )


@dataclass(frozen=True)
class Short(Codec):
    d: int
    gate: bool
    tiles: int
    warps: int
    slots: int = 0
    routes: int = 0
    tokens: int = 0
    unroll: int = 2
    beta = 4.0
    linear_beta = 25.0
    _values = NVFP4SiTUKernel._values
    _tanh = NVFP4SiTUKernel._tanh
    _quant = RegisterGate._quant

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        # m counts experts, each contributing ceil(slots/16) stripes.
        stripes = (max(self.slots, 1) + 15) // 16
        m = m * stripes
        self.kernel(x, args, m).launch(
            grid=(cute.ceil_div(m * (k // (self.tiles * 8)), self.warps), 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args, m):
        lane = cute.arch.lane_idx()
        i, t = lane // 4, lane % 4
        k = self.d if cutlass.const_expr(self.gate) else 128
        n = 256 if cutlass.const_expr(self.gate) else self.d
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        block = warp // (n // (8 * self.tiles))
        if block < m:
            self.run(x, args, block, warp, lane, i, t, k, n)

    @cute.jit
    def run(
        self,
        x,
        args,
        expert,
        warp,
        lane,
        i,
        t,
        k: cutlass.Constexpr,
        n: cutlass.Constexpr,
    ):
        b, sa, sb, factor, r, out, s, ids, inv = args
        stripes = (max(self.slots, 1) + 15) // 16
        stripe = expert % stripes
        expert = expert // stripes
        # Keep scale indexing in the original 128-row packed layout.
        row = expert * 128 + stripe * 16 + i
        row0, row1 = row, row + 8
        if cutlass.const_expr(self.gate):
            # Validate each assignment only once per warp. Invalid slots
            # have a safe read address and a zero multiplier below.
            token = Int32(-1)
            local = stripe * 16 + lane
            if (lane < 16) & (local < self.slots):
                slot = expert * self.slots + local
                candidate = Int32(ids[slot])
                if (candidate >= 0) & (candidate < self.tokens):
                    for rank in cutlass.range_constexpr(self.routes):
                        if inv[candidate * self.routes + rank] == slot:
                            token = candidate
            a = cute.arch.shuffle_sync(token, i)
            bidx = cute.arch.shuffle_sync(token, i + 8)
            row0 = cutlass.max(a, Int32(0))
            row1 = cutlass.max(bidx, Int32(0))
            eq0 = r[row0] if a >= 0 else Float32(0)
            eq1 = r[row1] if bidx >= 0 else Float32(0)
        col = warp % (n // (8 * self.tiles)) * (8 * self.tiles)
        c = cute.make_rmem_tensor(4 * self.tiles, Float32)
        c.fill(Float32(0))
        for kk in cutlass.range(k // 64, unroll=self.unroll):
            pa = x.iterator + row0 * (k // 2) + 32 * kk + t * 4
            pa1 = x.iterator + row1 * (k // 2) + 32 * kk + t * 4
            a0, a1 = word(pa), word(pa1)
            a2, a3 = word(pa + 16), word(pa1 + 16)
            ax = word(
                sa.iterator
                + self.scale_offset((row0 if t % 2 == 0 else row1) * k + 64 * kk, k)
            )
            for j in cutlass.range_constexpr(self.tiles):
                w = expert * n + col + 8 * j + i
                pb = b.iterator + w * (k // 2) + 32 * kk + t * 4
                bw = word(sb.iterator + self.scale_offset(w * k + 64 * kk, k))
                res = mma(
                    a0,
                    a1,
                    a2,
                    a3,
                    word(pb),
                    word(pb + 16),
                    c[j * 4],
                    c[j * 4 + 1],
                    c[j * 4 + 2],
                    c[j * 4 + 3],
                    ax,
                    bw,
                )
                for v in cutlass.range_constexpr(4):
                    c[j * 4 + v] = res[v]
        scale = factor[0] * factor[1]
        if cutlass.const_expr(self.gate):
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
            for j in cutlass.range_constexpr(self.tiles):
                for p in cutlass.range_constexpr(2):
                    at = (
                        ((expert * stripes + stripe) * 16 + i + p * 8) * self.d
                        + col
                        + j * 8
                        + t * 2
                    )
                    pair = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[
                            c[j * 4 + p * 2] * scale,
                            c[j * 4 + p * 2 + 1] * scale,
                        ],
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[out.iterator + at, pair],
                    )
