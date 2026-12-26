"""CuTe expert AdamW writeback, with optional NVFP4 peaks or packed weights."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4QuantConfig
from .mxfp8_saved import load_bf4, store_bf4
from .nvfp4_quant import NVFP4QuantKernel


@cute.jit
def read_f4(x, i):
    return nvvm.inline_ptx_hl(
        "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[x.iterator + i],
    )


@cute.jit
def record_peak(weights, peaks, i, compact: cutlass.Constexpr = False):
    peak = Int32(0)
    for j in cutlass.range_constexpr(4):
        peak = cutlass.max(peak, weights[j].bitcast(Int32) & 0x7FFFFFFF)
    peak = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
    if cutlass.const_expr(compact):
        # A 256-thread CTA owns 1,024 weights. Store one aligned FP32
        # partial per block for the shared cast and update finalizer.
        t = cute.arch.thread_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(8)
        )
        if t % 32 == 0:
            scratch[t // 32] = peak
        cute.arch.sync_threads()
        if t < 32:
            top = nvvm.redux_sync(scratch[t % 8], nvvm.ReductionKind.MAX, Int32(-1))
            if t == 0:
                peaks[i // 1024] = Float32(BFloat16(top.bitcast(Float32)))
    elif cute.arch.lane_idx() == 0:
        # Monotone rounding lets us round only the warp maximum.
        peaks[i // 128] = BFloat16(peak.bitcast(Float32))


# The fixed power-of-two factor is valid only for the guarded sparse study.
WEIGHT_SCALE = 1.0 / 1024


class _PackWeights(NVFP4QuantKernel):
    config = NVFP4QuantConfig(scale_layout="mma128")

    @cute.jit
    def _pack(self, values, i, data, scales, violation):
        # Quantize the rounded model copy, never the FP32 master.
        rounded = cute.make_rmem_tensor((4,), Float32)
        top = Int32(0)
        for j in cutlass.range_constexpr(4):
            rounded[j] = Float32(BFloat16(values[j]))
            top = cutlass.max(top, rounded[j].bitcast(Int32) & 0x7FFFFFFF)
        for j in cutlass.range_constexpr(2):
            top = cutlass.max(top, cute.arch.shuffle_sync_bfly(top, 1 << j))
        outer = Float32(WEIGHT_SCALE)
        scale = self._e4m3_scale(top.bitcast(Float32) / (Float32(6.0) * outer))
        inv = self._block_reciprocal(scale, outer)
        lo = self._quantize_pair(rounded[0] * inv, rounded[1] * inv)
        hi = self._quantize_pair(rounded[2] * inv, rounded[3] * inv)
        nvvm.inline_ptx_hl(
            "st.global.u16 [{$r0}], {$r1};",
            read_only_args=[data.iterator + i // 2, lo | (hi << 8)],
        )
        if cute.arch.lane_idx() % 4 == 0:
            row = i // self.pack_k
            col = (i % self.pack_k) // 16
            # Warp owns one 128-column span. Swizzle scales directly for MMA.
            offset = (row // 128 * (self.pack_k // 128) + col // 8) * 1024
            offset += (
                row % 32 * 16 + (row // 32) % 4 * 4 + col % 4 + (col // 4) % 2 * 512
            )
            scales[offset] = scale.bitcast(Uint8)
            # Integer comparisons also catch NaN and infinity. Whole zero
            # blocks have an exact representation for any positive factor.
            if (top > Float32(2688 * WEIGHT_SCALE).bitcast(Int32)) | (
                (top != 0) & (top < Float32(6 * WEIGHT_SCALE / 64).bitcast(Int32))
            ):
                nvvm.inline_ptx_hl(
                    "red.global.or.b32 [{$r0}], {$r1};",
                    read_only_args=[violation.iterator, Int32(1)],
                )


@dataclass(frozen=True)
class Writeback(_PackWeights):
    pack_k: int = 0

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args).launch(
            grid=(n // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        y = args[0]
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = (b * 256 + t) * 4
        v = read_f4(x, i)
        store_bf4(y, i, v)
        if cutlass.const_expr(self.pack_k != 0):
            self._pack(v, i, *args[1:])
        else:
            record_peak(v, args[1], i)


@cute.jit
def write_f4(x, i, v):
    nvvm.inline_ptx_hl(
        "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[x.iterator + i, v[0], v[1], v[2], v[3]],
    )


@cute.jit
def fma(a, b, c):
    return nvvm.inline_ptx_hl(
        "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Float32],
        read_only_args=[a, b, c],
    )


@cute.jit
def div(a, b):
    return nvvm.inline_ptx_hl(
        "div.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32],
        read_only_args=[a, b],
    )


@dataclass(frozen=True)
class ExpertAdamW(_PackWeights):
    """Four BF16 gradients per lane with FP32 masters and fused model copy."""

    collect_peaks: bool = False
    pack_k: int = 0
    compact_peaks: bool = False

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args).launch(
            grid=(n // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        g, m, v, y, scalars = args[:5]
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = (b * 256 + t) * 4
        w = read_f4(x, i)
        grad = load_bf4(g, i)
        if cutlass.const_expr(m.element_type == BFloat16):
            first = load_bf4(m, i)
            second = load_bf4(v, i)
        else:
            first = read_f4(m, i)
            second = read_f4(v, i)
        clip, decay, step, correction = read_f4(scalars, 0)
        new = cute.make_rmem_tensor((4,), Float32)
        mean = cute.make_rmem_tensor((4,), Float32)
        sq = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            u = grad[j] * clip
            uu = u * u
            mean[j] = fma(Float32(0.9), first[j], fma(Float32(-0.9), u, u))
            sq[j] = fma(Float32(0.95), second[j], fma(Float32(-0.95), uu, uu))
            denom = div(cute.sqrt(sq[j]), correction) + Float32(1e-8)
            new[j] = fma(-decay, w[j], w[j]) - div(step * mean[j], denom)
        write_f4(x, i, new)
        if cutlass.const_expr(m.element_type == BFloat16):
            store_bf4(m, i, mean)
            store_bf4(v, i, sq)
        else:
            write_f4(m, i, mean)
            write_f4(v, i, sq)
        store_bf4(y, i, new)
        if cutlass.const_expr(self.pack_k != 0):
            self._pack(new, i, *args[5:])
        elif cutlass.const_expr(self.collect_peaks):
            record_peak(new, args[5], i, self.compact_peaks)
