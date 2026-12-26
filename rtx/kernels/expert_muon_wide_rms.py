"""H128 D768 expert updates with a full CTA per matrix for RMS reduction."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .expert_adamw import div, fma, read_f4, record_peak, write_f4
from .mxfp8_saved import load_bf4, store_bf4


@dataclass(frozen=True)
class WideRMS:
    """Compute the post-NS5 scale, keeping the contiguous FP32 reduction tree."""

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args[0]).launch(grid=(n, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x, scales):
        matrix = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        vals = cute.make_rmem_tensor(4, Float32)
        vals.fill(0.0)
        for t in cutlass.range(48, unroll=8):
            v = load_bf4(x, matrix * 98304 + tid * 4 + t * 2048)
            for j in cutlass.range_constexpr(4):
                vals[j] += v[j] * v[j]
        total = ((vals[0] + vals[1]) + vals[2]) + vals[3]
        for j in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, 16 >> j)
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(16)
        )
        if lane == 0:
            sm[tid // 32] = total
        cute.arch.sync_threads()
        if tid < 32:
            norm = sm[lane % 16]
            for j in cutlass.range_constexpr(4):
                norm += cute.arch.shuffle_sync_bfly(norm, 8 >> j)
            if lane == 0:
                rms = nvvm.inline_ptx_hl(
                    "sqrt.rn.f32 {$w0}, {$r0};",
                    write_only_types=[Float32],
                    read_only_args=[norm * Float32(1 / 98304)],
                )
                if rms == 0.0:
                    rms = Float32(1.0)
                scales[matrix] = div(Float32(1.0), rms) * Float32(0.2)


@dataclass(frozen=True)
class WidePublish:
    peaks: bool

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, *args).launch(
            grid=(n * 96, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, master, direction, scales, rates, model, peaks):
        block = cute.arch.block_idx()[0]
        i = block * 1024 + cute.arch.thread_idx()[0] * 4
        w = read_f4(master, i)
        v = load_bf4(direction, i)
        scale = scales[block // 96]
        out = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            out[j] = fma(Float32(-0.0003), v[j] * scale, w[j] * rates[0])
        write_f4(master, i, out)
        store_bf4(model, i, out)
        if cutlass.const_expr(self.peaks):
            record_peak(out, peaks, i, True)
