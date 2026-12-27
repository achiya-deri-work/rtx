"""Static per-sample Sinkhorn column derivative with grouped history reads."""

import math

import cutlass
from cutlass import Float32, Int32, cute

from .routing_sinkhorn import SinkhornKernel


class ColumnGradient(SinkhornKernel):
    """One CTA per sample and group of experts, one output per input.

    For G=1,2,4,8, thread t owns expert t%G and rows t//G + 32*i. The
    cross-warp reduction continues the same power-of-two butterfly as the
    lane reduction. Every warp can sum the same published partials in registers.
    """

    def __init__(self, n, e, length, groups, chunk, replicate=False, *, factors=False):
        if (
            min(n, e, length) <= 0
            or n % length
            or groups not in (1, 2, 4, 8)
            or (groups == 8 and not replicate)
            or e % groups
            or length % 32
            or not 1 <= length // 32 <= 32
            or chunk not in (0, 1, 2, 4, 8, 16, 32)
            or (chunk and length // 32 % chunk)
            or (chunk and factors)
        ):
            raise ValueError(
                "Expected complete 32-lane columns and aligned history groups"
            )
        super().__init__(
            n, e, axis=1, threads=32 * groups, groups=groups, mode="backward"
        )
        self.length = length
        self.factors = factors
        self.items = length // 32
        self.chunk = chunk
        self.replicate = replicate
        self.levels = int(math.log2(groups))

    @cute.jit
    def __call__(self, x, row, col, history, out, prob, iteration: Int32, stream):
        self.kernel(x, history, out, prob, iteration).launch(
            grid=(self.n // self.length * self.e // self.groups, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, history, out, scores, iteration: Int32):
        tid = cute.arch.thread_idx()[0]
        vector = cute.arch.block_idx()[0] * self.groups + tid % self.groups
        base = (
            vector // self.e * self.length + tid // self.groups
        ) * self.e + vector % self.e
        if cutlass.const_expr(self.factors):
            h = 2 * iteration * (self.n + self.n // self.length * self.e)
            norm = history[h + 2 * self.n + vector]
        else:
            h = (2 * iteration + 1) * self.n * self.e + base
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.groups * self.groups,))
        )
        values = cute.make_rmem_tensor(self.items, Float32)
        saved = cute.make_rmem_tensor(self.items, Float32)
        total = Float32(0)
        for i in cutlass.range_constexpr(self.items):
            values[i] = x[base + i * 32 * self.e]
            if cutlass.const_expr(self.factors):
                offset = history[h + self.n + base // self.e + i * 32]
                saved[i] = cute.exp((scores[base + i * 32 * self.e] + offset) - norm)
            elif cutlass.const_expr(self.chunk == 0):
                saved[i] = history[h + i * 32 * self.e]
            total += values[i]
        if cutlass.const_expr(self.groups == 1):
            for level in cutlass.range_constexpr(5):
                total += cute.arch.shuffle_sync_bfly(total, 1 << level)
        elif cutlass.const_expr(self.replicate):
            # Rows in each warp differ by 1,2,...,16/G. Finish that
            # butterfly before each warp publishes its G partial sums.
            for level in cutlass.range_constexpr(5 - self.levels):
                total += cute.arch.shuffle_sync_bfly(total, self.groups << level)
            if tid % 32 < self.groups:
                scratch[(tid // 32) * self.groups + tid % self.groups] = total
            cute.arch.sync_threads()
            # One shared write per (warp,expert), followed by read-only
            # broadcast. No owner can reuse this range in this invocation.
            part = cute.make_rmem_tensor(self.groups, Float32)
            for j in cutlass.range_constexpr(self.groups):
                part[j] = scratch[j * self.groups + tid % self.groups]
            for level in cutlass.range_constexpr(self.levels):
                for j in cutlass.range_constexpr(self.groups >> (level + 1)):
                    part[j] = part[2 * j] + part[2 * j + 1]
            total = part[0]
        else:
            total = self.reduce(total, scratch, tid, False)
        if cutlass.const_expr(self.chunk == 0):
            for i in cutlass.range_constexpr(self.items):
                out[base + i * 32 * self.e] = values[i] - saved[i] * total
        else:
            for group in cutlass.range_constexpr(self.items // self.chunk):
                for j in cutlass.range_constexpr(self.chunk):
                    i = group * self.chunk + j
                    saved[i] = history[h + i * 32 * self.e]
                for j in cutlass.range_constexpr(self.chunk):
                    i = group * self.chunk + j
                    out[base + i * 32 * self.e] = values[i] - saved[i] * total
