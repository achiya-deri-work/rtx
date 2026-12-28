"""Two RHT16 or RHT128 MS-EDEN gradient orientations from one BF16 input tile."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import Codec
from .situ_eden_peaks import GradientPeaks, _warp_max


@dataclass(frozen=True)
class DualGradient(Codec):
    partials: bool = False
    rotated: bool = True
    refine = True
    ptx_pairs = False
    rotation_size = 16
    vpl = 16

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, m, k).launch(
            grid=(m * k // 4096, 1, 1), block=(256, 1, 1), stream=stream
        )

        if cutlass.const_expr(self.partials):
            GradientPeaks().finish(args[6], args[7], m * k // 4096).launch(
                grid=(2, 1, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        sx, sw, qx, tx, qw, tw = args[:6]
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        col = block % (k // 128) * 128
        row = block // (k // 128) * 32
        lr = tid // 8
        start = (row + lr) * k + col + tid % 8 * 16
        t = cute.make_rmem_tensor(16, Float32)
        for u in cutlass.range_constexpr(2):
            words = nvvm.inline_ptx_hl(
                "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Uint32] * 4,
                read_only_args=[x.iterator + start + 8 * u],
            )
            for j in cutlass.range_constexpr(4):
                t[u * 8 + 2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
                t[u * 8 + 2 * j + 1] = (
                    Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
                )
        # Each lane keeps a row group and stages a second copy signed
        # along tokens. XOR the row into the bank, separating lane pairs
        # that read the same column from the two halves of the tile.
        smem = cutlass.memory.SmemAllocator()
        scratch = smem.allocate_tensor(
            Float32, cute.make_layout((32, 128), stride=(128, 1))
        )
        sign = Float32(1)
        if cutlass.const_expr(self.rotated):  # noqa: SIM102
            if sw[(row + lr) % 128] < Float32(0.5):
                sign = Float32(-1)
        for j in cutlass.range_constexpr(16):
            sc = (j * 8 + tid % 8) ^ ((lr % 4) * 8) ^ ((lr // 16) * 16)
            scratch[lr, sc] = t[j] * sign
        px = self.wide_eden(t, sx, qx, tx, start, rotate=self.rotated)
        cute.arch.sync_threads()
        axis = tid // 2
        column = col + (axis % 8) * 16 + axis // 8
        local = tid % 2 * 16
        for j in cutlass.range_constexpr(16):
            t[j] = scratch[local + j, axis ^ ((j % 4) * 8) ^ local]
        pw = self.wide_eden(
            t, sw, qw, tw, column * m + row + local, rotate=self.rotated, presigned=True
        )

        if cutlass.const_expr(self.partials):
            # One BF16 scale per lane per orientation, one FP32 maximum
            # per CTA. Keep scratch separate until all transpose reads finish.
            peaks = smem.allocate_tensor(Int32, cute.make_layout(16))
            px, pw = _warp_max(px), _warp_max(pw)
            if tid % 32 == 0:
                peaks[tid // 32] = px
                peaks[8 + tid // 32] = pw
            cute.arch.sync_threads()
            if tid < 64:
                axis_id = tid // 32
                value = _warp_max(peaks[8 * axis_id + tid % 8])
                if tid % 32 == 0:
                    args[6][axis_id * (m * k // 4096) + block] = value.bitcast(Float32)


class GuardedDualGradient(DualGradient):
    """Keep zero elements on the corrected reciprocal path, including -0."""

    zero_safe = True


@dataclass(frozen=True)
class DualGradient128(Codec):
    """One 128x128 tile, signed independently along each reduction axis.

    Eight lanes own each row. Keep BF16 pairs in 32 KiB of shared
    memory until the barrier, then give eight lanes a column pair.
    The row XOR separates both reads and writes across banks.
    """

    threads: int = 256
    refine = True
    ptx_pairs = False
    rotation_size = 128
    vpl = 16
    vector_signs = True

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, m, k).launch(
            grid=(m * k // 16384, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        sx, sw, qx, tx, qw, tw = args
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        col = block % (k // 128) * 128
        row = block // (k // 128) * 128
        lane = tid % 8
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout((128, 64), stride=(64, 1))
        )
        for i in cutlass.range(0, 1024 // self.threads, unroll=1):
            lr = tid // 8 + i * (self.threads // 8)
            start = (row + lr) * k + col + lane * 16
            t = cute.make_rmem_tensor(16, Float32)
            for u in cutlass.range_constexpr(2):
                words = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[x.iterator + start + 8 * u],
                )
                for j in cutlass.range_constexpr(4):
                    sc = ((u * 4 + j) * 8 + lane) ^ ((lr % 4) * 8) ^ (lr // 16)
                    scratch[lr, sc] = words[j]
                    t[u * 8 + 2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
                    t[u * 8 + 2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
            self.wide_eden(t, sx, qx, tx, start)
        cute.arch.sync_threads()
        for i in cutlass.range(0, 512 // self.threads, unroll=1):
            axis = tid // 8 + i * (self.threads // 8)
            start = (col + axis * 2) * m + row + lane * 16
            a = cute.make_rmem_tensor(16, Float32)
            b = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                sc = (axis % 8 * 8 + axis // 8) ^ ((j % 4) * 8) ^ lane
                word = scratch[lane * 16 + j, sc]
                a[j] = Uint16(word).bitcast(BFloat16).to(Float32)
                b[j] = Uint16(word >> 16).bitcast(BFloat16).to(Float32)
            self.wide_eden(a, sw, qw, tw, start)
            self.wide_eden(b, sw, qw, tw, start + m)
