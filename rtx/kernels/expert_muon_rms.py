"""Experimental D512 H128 RMS writeback for a rounded BF16 Muon direction."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .expert_adamw import div, fma, read_f4, record_peak, write_f4
from .mxfp8_saved import load_bf4, store_bf4


@dataclass(frozen=True)
class MatrixEnergy:
    """Match the FP32 reduction order for a contiguous 65536-element matrix."""

    warps: int = 1

    def __post_init__(self):
        if self.warps not in (1, 2, 4, 8):
            raise ValueError("Expected one, two, four or eight warps")

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args[0]).launch(
            grid=(n * 16 // self.warps, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, partial):
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        offset = warp // 16 * 65536 + warp % 16 * 128 + lane * 4
        sums = cute.make_rmem_tensor(4, Float32)
        sums.fill(0.0)
        for t in cutlass.range(32, unroll=8):
            v = load_bf4(x, offset + t * 2048)
            for j in cutlass.range_constexpr(4):
                sums[j] += v[j] * v[j]
        val = ((sums[0] + sums[1]) + sums[2]) + sums[3]
        for j in cutlass.range_constexpr(5):
            val += cute.arch.shuffle_sync_bfly(val, 16 >> j)
        if lane == 0:
            partial[warp] = val


@cute.jit
def matrix_scale(partial, b):
    # Duplicate the same reduction over both half warps.
    value = partial[b * 16 + cute.arch.lane_idx() % 16]
    for j in cutlass.range_constexpr(4):
        value += cute.arch.shuffle_sync_bfly(value, 8 >> j)
    rms = nvvm.inline_ptx_hl(
        "sqrt.rn.f32 {$w0}, {$r0};",
        write_only_types=[Float32],
        read_only_args=[value * Float32(1 / 65536)],
    )
    if rms == 0.0:
        rms = Float32(1.0)
    return div(Float32(1.0), rms) * Float32(0.2)


@dataclass(frozen=True)
class RMSPublish:
    """Rates are decay and negative base LR without any shape multiplier."""

    peaks: bool = False

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, *args).launch(
            grid=(n * 64, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, master, direction, partial, rates, model, peaks):
        block = cute.arch.block_idx()[0]
        i = block * 1024 + cute.arch.thread_idx()[0] * 4
        old = read_f4(master, i)
        v = load_bf4(direction, i)
        scale = matrix_scale(partial, block // 64)
        out = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            out[j] = fma(rates[1], v[j] * scale, old[j] * rates[0])
        write_f4(master, i, out)
        store_bf4(model, i, out)
        if cutlass.const_expr(self.peaks):
            record_peak(out, peaks, i, True)
