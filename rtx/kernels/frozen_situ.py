"""Candidate for one current input scale shared by several frozen SiTU banks."""

import cutlass
from cutlass import Float32, Int32, cute

from .situ_eden_peaks import Peaks, _block_max


class BankPeaks(Peaks):
    @cute.jit
    def __call__(self, x, args, m: Int32, width: Int32, stream):
        r, partial, factors = args[:3]
        # No weight tiles are launched. Reuse the exact training equalizer.
        self.rows(x, x, x, r, args[3], partial, m).launch(
            grid=(m // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish_banks(partial, factors, m, args[3:]).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def finish_banks(self, partial, factors, m: Int32, banks):
        result = _block_max(partial, Int32(0), m)
        if cute.arch.thread_idx()[0] == 0:
            peak = cute.arch.fmax(result.bitcast(Float32), Float32(1e-20), nan=True)
            for i in cutlass.range_constexpr(len(banks)):
                factors[4 * i] = peak * Float32(1 / 1536)
                factors[4 * i + 1] = banks[i][0]
                factors[4 * i + 2] = Float32(1 / 16)
                factors[4 * i + 3] = banks[i][1]
