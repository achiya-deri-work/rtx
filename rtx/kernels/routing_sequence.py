"""Fixed-size, unpadded Sinkhorn columns. Preserve the staged FP32 sum tree."""

from functools import lru_cache

import cutlass
from cutlass import Float32, Int32, cute

from .routing_flat import FlatRows
from .routing_sequence_grad import ColumnGradient
from .routing_sinkhorn import SinkhornKernel
from .routing_varlen import build, fake


class FixedColumns(SinkhornKernel):
    def __init__(self, n, e, k, length, threads, groups, mode, steps, *, factors=False):
        self.factors = factors
        self.columns = n // length * e
        super().__init__(n, e, axis=1, threads=threads, groups=groups, mode=mode)
        self.k, self.length, self.steps = k, length, steps
        self.stride = threads // groups
        self.items = length // self.stride

    @cute.jit
    def __call__(self, x, row, col, history, out, prob, iteration: Int32, stream):
        self.kernel(x, row, col, history, out, prob, iteration).launch(
            grid=(self.n // self.length * self.e // self.groups, 1, 1),
            block=(self.threads, 1, 1), stream=stream,
        )

    @cute.kernel
    def kernel(self, x, row, col, history, out, prob, iteration: Int32):
        tid = cute.arch.thread_idx()[0]
        vector = cute.arch.block_idx()[0] * self.groups + tid % self.groups
        first = vector // self.e * self.length + tid // self.groups
        expert = vector % self.e
        if cutlass.const_expr(self.factors):
            base = 2 * iteration * (self.n + self.columns)
        else:
            base = (2 * iteration + 1) * self.n * self.e
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.groups * (self.threads // 32),)))
        values = cute.make_rmem_tensor((self.items,), Float32)
        total = Float32(0)
        maximum = Float32(float("-inf"))
        for i in cutlass.range_constexpr(self.items):
            r = first + i * self.stride
            value = x[r * self.e + expert]
            if cutlass.const_expr(self.mode == "forward"):
                value += row[r]
                maximum = cute.arch.fmax(maximum, value)
            else:
                total += value
            values[i] = value
        if cutlass.const_expr(self.mode == "forward"):
            maximum = self.reduce(maximum, scratch, tid, True)
            for i in cutlass.range_constexpr(self.items):
                total += cute.exp(values[i] - maximum)
        total = self.reduce(total, scratch, tid, False)
        if cutlass.const_expr(self.mode == "forward"):
            norm = maximum + cute.log(total)
            shift = cute.log(Float32(self.length * self.k) / Float32(self.e)) - norm
            if tid < self.groups:
                col[vector] = shift
                if cutlass.const_expr(self.factors):
                    history[base + 2 * self.n + vector] = norm
                    history[base + 2 * self.n + self.columns + vector] = shift
        elif cutlass.const_expr(self.factors):
            norm = history[base + 2 * self.n + vector]
        for i in cutlass.range_constexpr(self.items):
            idx = (first + i * self.stride) * self.e + expert
            if cutlass.const_expr(self.mode == "forward"):
                if cutlass.const_expr(not self.factors):
                    history[base + idx] = cute.exp(values[i] - norm)
                if iteration == self.steps - 1:
                    logp = values[i] + shift
                    out[idx] = logp
                    prob[idx] = cute.exp(logp)
            elif cutlass.const_expr(self.factors):
                # prob carries the original affinity in the backward ABI.
                offset = history[base + self.n + first + i * self.stride]
                weight = cute.exp((prob[idx] + offset) - norm)
                out[idx] = values[i] - weight * total
            else:
                out[idx] = values[i] - history[base + idx] * total


def gradient_plan(n, e, k, length, steps, threads, groups, backward):
    # The 128/4 reduction adds adjacent logical rows in butterfly order.
    # Replicated 256/8 preserves that tree. Ordinary 256/8 does not.
    if (backward and n in (8192, 16384, 32768)
            and (e, k, length, steps, threads, groups) == (32, 4, 512, 5, 128, 4)):
        return (8, 0, True)
    return None


@lru_cache(maxsize=64)
def compile_fixed(n, e, k, length, steps, threads, groups, backward, *, gradient="auto", factors=False):
    """Use None for the original columns, or (expert group, load chunk, replicate)."""
    if gradient == "auto":
        gradient = gradient_plan(n, e, k, length, steps, threads, groups, backward)
    mode = "backward" if backward else "forward"
    if gradient is not None:
        if not backward or (threads, groups) != (128, 4):
            raise ValueError("History schedules require the 128/4 backward reduction")
        column_op = ColumnGradient(n, e, length, *gradient, factors=factors)
    else:
        column_op = FixedColumns(n, e, k, length, threads, groups, mode, steps, factors=factors)
    matrix = fake(Float32, n * e)
    history = fake(Float32, 2 * steps * ((n + n // length * e) if factors else n * e))
    row = fake(Float32, 1 if backward else n)
    col = fake(Float32, 1 if backward else n // length * e)
    rows = build(FlatRows(n, e, k, threads, mode, length, factors=factors),
                 matrix, col, matrix if backward and factors else row, history, matrix, Int32(0))
    columns = build(column_op,
                    matrix, row, col, history, matrix, matrix, Int32(0))
    return rows, columns
