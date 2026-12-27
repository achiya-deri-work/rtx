"""Fused dY scale rounding and BF16-source dX/dW operands, fixed outer factors.

SaveBoth packs two independent axes from a single read of a 32 x 128 tile.
RoundAxes defers the transpose until backward. Each CTA either rounds scales
or transposes 32 x 64 BF16 values. All inputs exist at launch. The only
barrier is private to a transpose CTA. Both use two eight-value loss sums
to keep grid selection identical to the fixed PairPack, including ties.
"""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import Codec, Prepare


@dataclass(frozen=True)
class SaveBoth(Codec):
    @cute.jit
    def wide_candidate(self, t, scale):
        # Same pair accumulation and final addition as PairPack's two lanes.
        a, b = cute.make_rmem_tensor(8, Float32), cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(8):
            a[j], b[j] = t[j], t[j + 8]
        ea, qa = self._local_candidate(a, scale)
        eb, qb = self._local_candidate(b, scale)
        return ea + eb, (qa, qb)

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, m, k).launch(
            grid=(x.shape[0] // 4096 + args[0].shape[0] // 4096, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def encode(self, t, q, s, at, width, outer):
        peak = Int32(0)
        for i in cutlass.range_constexpr(16):
            peak = cutlass.max(peak, t[i].bitcast(Int32) & 0x7FFFFFFF)
        h = peak.bitcast(Float32) / outer
        scale = self._e4m3_scale(h / Float32(6))
        err, words = self.wide_candidate(t, scale.to(Float32) * outer)
        a, b = words[0], words[1]
        alt = self._e4m3_scale(h / Float32(4))
        loss, tmp = self.wide_candidate(t, alt.to(Float32) * outer)
        if loss < err:
            scale, a, b = alt, tmp[0], tmp[1]
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + at // 2, a, b],
        )
        s[self.scale_offset(at, width)] = scale.bitcast(Uint8)

    @cute.jit
    def tile(self, x, q, s, qt, st, outer, m, k, block, scratch):
        tid = cute.arch.thread_idx()[0]
        row = block // (k // 128) * 32
        col = block % (k // 128) * 128
        lr = tid // 8
        at = (row + lr) * k + col + tid % 8 * 16
        t = cute.make_rmem_tensor(16, Float32)
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + at],
        )
        for j in cutlass.range_constexpr(8):
            t[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            t[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
        for j in cutlass.range_constexpr(16):
            sc = (j * 8 + tid % 8) ^ ((lr % 4) * 8) ^ ((lr // 16) * 16)
            scratch[lr, sc] = t[j]
        self.encode(t, q, s, at, k, outer)
        cute.arch.sync_threads()
        axis = tid // 2
        column = col + (axis % 8) * 16 + axis // 8
        local = tid % 2 * 16
        for j in cutlass.range_constexpr(16):
            t[j] = scratch[local + j, axis ^ ((j % 4) * 8) ^ local]
        self.encode(t, qt, st, column * m + row + local, m, outer)

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        w, qx, ax, qw, aw, xt, xa, wt, wa, f = args
        block = cute.arch.block_idx()[0]
        split = m * k // 4096
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((32, 128), stride=(128, 1))
        )
        if (block == 0) & (cute.arch.thread_idx()[0] == 0):
            f[0], f[1] = Float32(1 / 128), Float32(1 / 1024)
        if block < split:
            self.tile(x, qx, ax, xt, xa, Float32(1 / 128), m, k, block, scratch)
        else:
            self.tile(
                w,
                qw,
                aw,
                wt,
                wa,
                Float32(1 / 1024),
                w.shape[0] // k,
                k,
                block - split,
                scratch,
            )


@dataclass(frozen=True)
class RoundBoth:
    op: Prepare
    second: Prepare

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(self.op.extra + self.second.extra, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def emit(self, t, peak, u, s, f, block, outer, other: cutlass.Constexpr):
        idx = block * 128 + cute.arch.thread_idx()[0]
        scale = self.op.rounder.tensor_scale(peak)
        if idx == 0:
            f[0], f[1] = scale, outer
        if cutlass.const_expr(other):
            self.second.round4(t, scale, u, s, idx)
        else:
            self.op.round4(t, scale, u, s, idx)

    @cute.kernel
    def kernel(self, x, args):
        w, mx, mw, ux, uw, sx, sw, fx, fw = args
        block = cute.arch.block_idx()[0]
        if block < self.op.extra:
            self.emit(x, mx, ux, sx, fx, block, Float32(1 / 1024), False)
        else:
            self.emit(w, mw, uw, sw, fw, block - self.op.extra, Float32(1 / 128), True)


@dataclass(frozen=True)
class RoundAxes(SaveBoth):
    rounding: RoundBoth

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.mix(x, args, m, k).launch(
            grid=(
                self.rounding.op.extra
                + self.rounding.second.extra
                + x.shape[0] // 2048
                + args[0].shape[0] // 2048,
                1,
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def column(self, x, q, s, outer, m, k, block, scratch):
        tid = cute.arch.thread_idx()[0]
        row = block // (k // 64) * 32
        col = block % (k // 64) * 64
        lr = tid // 4
        group = tid % 4
        at = (row + lr) * k + col + 16 * group
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + at],
        )
        mask = lr % 8 ^ (lr // 16 * 16) ^ (group // 2 * 8)
        for j in cutlass.range_constexpr(8):
            scratch[lr * 64 + ((group * 16 + 2 * j) ^ mask)] = (
                Uint16(words[j]).bitcast(BFloat16).to(Float32)
            )
            scratch[lr * 64 + ((group * 16 + 2 * j + 1) ^ mask)] = (
                Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
            )
        cute.arch.sync_threads()
        t = cute.make_rmem_tensor(16, Float32)
        local = tid % 2 * 16
        axis = tid // 2
        for j in cutlass.range_constexpr(16):
            t[j] = scratch[
                (local + j) * 64 + (axis ^ (j % 8) ^ local ^ (axis // 32 * 8))
            ]
        self.encode(t, q, s, (col + axis) * m + row + local, m, outer)

    @cute.kernel
    def mix(self, x, args, m: Int32, k: Int32):
        w, xt, xa, wt, wa, tx, tw, mx, mw, ux, uw, sx, sw, fx, fw = args
        count = self.rounding.op.extra + self.rounding.second.extra
        block = cute.arch.block_idx()[0]
        if block < count:
            if block < self.rounding.op.extra:
                self.rounding.emit(tx, mx, ux, sx, fx, block, Float32(1 / 1024), False)
            else:
                self.rounding.emit(
                    tw,
                    mw,
                    uw,
                    sw,
                    fw,
                    block - self.rounding.op.extra,
                    Float32(1 / 128),
                    True,
                )
        else:
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout(2048)
            )
            b = block - count
            split = m * k // 2048
            if b < split:
                self.column(x, xt, xa, Float32(1 / 128), m, k, b, scratch)
            else:
                self.column(
                    w, wt, wa, Float32(1 / 1024), w.shape[0] // k, k, b - split, scratch
                )


@dataclass(frozen=True)
class SaveOne(SaveBoth):
    """Publish the two orientations of a single operand at its producer."""
    weight: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.single(x, args, m, k).launch(
            grid=(m * k // 4096, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def single(self, x, args, m: Int32, k: Int32):
        q, s, qt, st, f = args
        block = cute.arch.block_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((32, 128), stride=(128, 1))
        )
        if (block == 0) & (cute.arch.thread_idx()[0] == 0):
            f[0], f[1] = Float32(1 / 128), Float32(1 / 1024)
        outer = Float32(1 / 1024) if cutlass.const_expr(self.weight) else Float32(1 / 128)
        self.tile(x, q, s, qt, st, outer, m, k, block, scratch)
