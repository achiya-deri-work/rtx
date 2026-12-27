"""Real-token segmented transport. Hard assignment uses the ordinary flat solver."""

from functools import lru_cache

import cutlass
from cutlass import Float32, Int32, cute

from .routing_flat import FlatRows
from .routing_sinkhorn import SinkhornKernel
from .routing_varlen import build, fake


class SegmentedRows(FlatRows):
    @cute.jit
    def __call__(
        self, x, other, shift, history, out, iteration: Int32, sequence, stream
    ):
        self.kernel(x, other, shift, history, out, iteration, sequence).launch(
            grid=(cute.ceil_div(self.n, self.warps), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )


class SegmentedColumns(SinkhornKernel):
    """CTA (sequence, expert group), lane j owns token j//groups and its stride.

    Each warp publishes partials in scratch[warp, group]. The inherited
    reduction synchronizes before broadcasting and before scratch reuse.
    A register prefix covers common lengths. Longer tails stream in order.
    """

    def __init__(self, n, b, e, k, steps, threads, groups, mode):
        super().__init__(n, e, axis=1, threads=threads, groups=groups, mode=mode)
        self.k, self.steps, self.b = k, steps, b
        self.stride = threads // groups
        self.cache = min(16, (n + self.stride - 1) // self.stride)

    @cute.jit
    def __call__(self, x, row, col, history, out, aux, cu, iteration: Int32, stream):
        self.kernel(x, row, col, history, out, aux, cu, iteration).launch(
            grid=(cute.ceil_div(self.e, self.groups), self.b, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, row, col, history, out, aux, cu, iteration: Int32):
        tid = cute.arch.thread_idx()[0]
        block, seq, _ = cute.arch.block_idx()
        expert = block * self.groups + tid % self.groups
        vector = seq * self.e + expert
        start, end = cu[seq], cu[seq + 1]
        first = start + tid // self.groups
        base = 2 * iteration * (self.n + self.b * self.e)
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.groups * (self.threads // 32),))
        )
        # Uniform across the CTA, including at every barrier. Empty slots
        # have no consumers. Never take log(0) or touch their token storage.
        if end > start:
            values = cute.make_rmem_tensor((self.cache,), Float32)
            total = Float32(0)
            high = Float32(float("-inf"))
            for i in cutlass.range_constexpr(self.cache):
                r = first + i * self.stride
                value = Float32(float("-inf") if self.mode == "forward" else 0)
                if r < end and expert < self.e:
                    value = x[r * self.e + expert]
                    if cutlass.const_expr(self.mode == "forward"):
                        value += row[r]
                values[i] = value
                if cutlass.const_expr(self.mode == "forward"):
                    high = cute.arch.fmax(high, value)
                else:
                    total += value
            tail = first + self.cache * self.stride
            for r in cutlass.range(tail, end, self.stride, unroll=1):
                if expert < self.e:
                    value = x[r * self.e + expert]
                    if cutlass.const_expr(self.mode == "forward"):
                        high = cute.arch.fmax(high, value + row[r])
                    else:
                        total += value
            if cutlass.const_expr(self.mode == "forward"):
                high = self.reduce(high, scratch, tid, True)
                for i in cutlass.range_constexpr(self.cache):
                    total += cute.exp(values[i] - high)
                for r in cutlass.range(tail, end, self.stride, unroll=1):
                    if expert < self.e:
                        total += cute.exp((x[r * self.e + expert] + row[r]) - high)
            total = self.reduce(total, scratch, tid, False)
            if expert < self.e:
                if cutlass.const_expr(self.mode == "forward"):
                    norm = high + cute.log(total)
                    shift = (
                        cute.log(Float32((end - start) * self.k) / Float32(self.e))
                        - norm
                    )
                    if tid < self.groups:
                        col[vector] = shift
                        history[base + 2 * self.n + vector] = norm
                        history[base + 2 * self.n + self.b * self.e + vector] = shift
                    if iteration == self.steps - 1:
                        for r in cutlass.range(first, end, self.stride, unroll=1):
                            idx = r * self.e + expert
                            logp = (x[idx] + row[r]) + shift
                            out[idx] = logp
                            aux[idx] = cute.exp(logp)
                else:
                    norm = history[base + 2 * self.n + vector]
                    for r in cutlass.range(first, end, self.stride, unroll=1):
                        idx = r * self.e + expert
                        offset = history[base + self.n + r]
                        weight = cute.exp((aux[idx] + offset) - norm)
                        out[idx] = x[idx] - weight * total


@lru_cache(maxsize=128)
def compile_pooled(n, b, e, k, steps, threads, groups, backward):
    mode = "backward" if backward else "forward"
    matrix = fake(Float32, n * e)
    history = fake(Float32, 2 * steps * (n + b * e))
    row = fake(Float32, 1 if backward else n)
    col = fake(Float32, 1 if backward else b * e)
    rows = build(
        SegmentedRows(n, e, k, threads, mode, factors=True, pools=b),
        matrix,
        col,
        matrix if backward else row,
        history,
        matrix,
        Int32(0),
        fake(Int32, n),
    )
    columns = build(
        SegmentedColumns(n, b, e, k, steps, threads, groups, mode),
        matrix,
        row,
        col,
        history,
        matrix,
        matrix,
        fake(Int32, b + 1),
        Int32(0),
    )
    return rows, columns
