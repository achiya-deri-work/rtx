"""One input reduction for published H128 experts and a dense SiTU branch."""

from cutlass import Float32, Int32, cute

from .situ_eden_peaks import Peaks, _block_max


class MixedPeaks(Peaks):
    """Keep shared maxima separate from the two optimizer summary banks."""

    @property
    def summaries(self):
        return self.k * self.experts // 256

    @cute.jit
    def __call__(self, x, args, m: Int32, width: Int32, stream):
        count = 2 * self.h + self.k + 3 * self.summaries
        self.scan(x, args[:7], m).launch(
            grid=((m + count) // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.reduce(args[6], args[7], args[8], m).launch(
            grid=(5, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def scan(self, x, args, m: Int32):
        gu, down, pg, pd, r, ones, partial = args
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        if row < m:
            self.input_row(x, row, lane, r, partial)
        else:
            i = row - m
            dense = 2 * self.h + self.k
            peak = Float32(0)
            if i < 2 * self.h:
                peak = self.peak(gu, i, self.k)
            elif i < dense:
                peak = self.peak(down, i - 2 * self.h, self.h)
            elif i < dense + 2 * self.summaries:
                peak = self.peak(pg, i - dense, 256)
            else:
                peak = self.peak(pd, i - dense - 2 * self.summaries, 256)
            if lane == 0:
                if i < dense:
                    ones[i] = Float32(1)
                partial[row] = peak

    @cute.kernel
    def reduce(self, partial, routed, shared, m: Int32):
        idx = cute.arch.block_idx()[0]
        g = m + 2 * self.h
        d = g + self.k
        pg = d + 2 * self.summaries
        lo, hi = Int32(0), m
        if idx == 1:
            lo, hi = m, g
        if idx == 2:
            lo, hi = g, d
        if idx == 3:
            lo, hi = d, pg
        if idx == 4:
            lo, hi = pg, pg + self.summaries
        result = _block_max(partial, lo, hi)
        if cute.arch.thread_idx()[0] == 0:
            f = cute.arch.fmax(
                result.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            if idx == 0:
                routed[0] = f
                shared[0] = f
                routed[2] = Float32(1 / 16)
                shared[2] = Float32(1 / 16)
            elif idx == 1:
                shared[1] = f
            elif idx == 2:
                shared[3] = f
            elif idx == 3:
                routed[1] = f
            else:
                routed[3] = f
