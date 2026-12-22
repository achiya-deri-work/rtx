"""One BF16 dY load for both MXFP8 orientations. Each scale still covers 32 values."""

from dataclasses import dataclass

import cutlass
from cutlass import Int32, Int64, cute

from .mxfp8_saved import launch, load_bf4, store4
from .mxfp8_saved_dw import Reblock, exchange, put, transpose_tile


@dataclass(frozen=True)
class VectorQuad:
    m: int
    n: int
    k: int
    groups: int = 4

    @cute.jit
    def __call__(self, dy, args, m: Int32, n: Int32, stream):
        total = (self.m * self.n + self.n * self.k + self.m * self.k) // (
            1024 * self.groups
        )
        self.kernel(dy, *args).launch(
            grid=(total, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, dy, w, x, y, wt, yt, xt, sy, swt, syt, sxt):
        block = cute.arch.block_idx()[0]
        a = cutlass.const_expr(self.m * self.n // (1024 * self.groups))
        b = cutlass.const_expr(a + self.n * self.k // (1024 * self.groups))
        # Three sections pack dY, W.T and X.T. Only dY needs both
        # orientations. Exchange original FP32 values before rounding.
        buf = exchange(self.groups)
        if block < a:
            self.tile(dy, yt, syt, y, sy, buf, block, self.m, self.n, True)
        elif block < b:
            self.tile(w, wt, swt, y, sy, buf, block - a, self.n, self.k, False)
        else:
            self.tile(x, xt, sxt, y, sy, buf, block - b, self.m, self.k, False)

    @cute.jit
    def tile(
        self,
        x,
        xt,
        sxt,
        y,
        sy,
        buf,
        block,
        rows: cutlass.Constexpr,
        cols: cutlass.Constexpr,
        both: cutlass.Constexpr,
    ):
        lane = cute.arch.lane_idx()
        r = cute.arch.warp_idx() * 4 + lane // 8
        c = lane % 8 * 4
        panel = block // (cols // 32)
        feature = block % (cols // 32)
        group = panel * self.groups
        for g in cutlass.range_constexpr(self.groups):
            row = (group + g) * 32 + r
            src = row * cols + feature * 32 + c
            v = load_bf4(x, src)
            put(buf, r, c, v, g)
            if cutlass.const_expr(both):
                # Native MMA128 scale address for the untransposed dY tile.
                si = (
                    (row // 128) * (cols // 128) * 512
                    + (row % 32) * 16
                    + row // 32 % 4 * 4
                    + feature // 4 * 512
                    + feature % 4
                )
                store4(v, y, sy, src, si, lane)
        cute.arch.sync_threads()
        transpose_tile(
            buf, xt, sxt, Int32(0), feature * 32, group, rows, True, self.groups
        )


def compile_vector_quad(m, n, k):
    if any(i <= 0 or i % 128 for i in (m, n, k)) or max(m * n, m * k, n * k) >= 2**31:
        raise ValueError(
            "vector_quad needs complete 128 tiles and signed int32 offsets"
        )
    op = VectorQuad(m, n, k)

    def run(dy, w, _dy, x, *outputs):
        # Contiguous slices can begin at odd BF16 offsets.
        sources = tuple(t if t.data_ptr() % 8 == 0 else t.clone() for t in (dy, w, x))
        launch(op, m, n, *sources, *outputs)

    return run


@dataclass(frozen=True)
class GateTransposes(VectorQuad):
    """Pack W.T for dX and X.T for dW after the derivative emits both dP views."""

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        blocks = (self.m + self.n) * self.k // (1024 * self.groups)
        self.kernel(x, *args).launch(
            grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, w, xt, wt, sxt, swt):
        block = cute.arch.block_idx()[0]
        border = cutlass.const_expr(self.m * self.k // (1024 * self.groups))
        buf = exchange(self.groups)
        # The row-output arguments are dead at compile time in both sections.
        if block < border:
            self.tile(x, xt, sxt, xt, sxt, buf, block, self.m, self.k, False)
        else:
            self.tile(w, wt, swt, wt, swt, buf, block - border, self.n, self.k, False)


@dataclass(frozen=True)
class SavedDown(VectorQuad):
    """Use one dY read for dH and dW. Reblock the saved hidden only for dW."""

    @cute.jit
    def __call__(self, dy, args, m: Int32, n: Int32, stream):
        total = (self.m * self.n + self.n * self.k + self.m * self.k) // (
            1024 * self.groups
        )
        self.kernel(dy, *args).launch(
            grid=(total, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, dy, w, p, s, y, wt, yt, xt, sy, swt, syt, sxt):
        block = cute.arch.block_idx()[0]
        a = cutlass.const_expr(self.m * self.n // (1024 * self.groups))
        b = cutlass.const_expr(a + self.n * self.k // (1024 * self.groups))
        buf = exchange(self.groups)
        if block < a:
            self.tile(dy, yt, syt, y, sy, buf, block, self.m, self.n, True)
        elif block < b:
            self.tile(w, wt, swt, y, sy, buf, block - a, self.n, self.k, False)
        else:
            feature = (block - b) % (self.k // 32) * 32
            group = (block - b) // (self.k // 32) * self.groups
            self.operand(
                p,
                s,
                xt,
                sxt,
                buf,
                Int64(0),
                feature,
                group,
                Int32(self.m),
                Int32(self.k),
                Int32(self.m),
                False,
            )

    operand = Reblock.operand
    native = True
    vector = True
