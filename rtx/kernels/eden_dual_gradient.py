"""Two RHT16 MS-EDEN gradient orientations from one BF16 input tile."""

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
