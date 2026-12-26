"""Fuse one E128 QB cutoff with a coalesced store in expert-major order."""

from functools import lru_cache

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute

from rtx import _routing_hard as hard
from rtx.kernels.routing_selection import (
    ByteQuantileKernel,
    ordered_float,
    unordered_float,
)


class Rows:
    def __init__(self, rows, warps):
        self.n, self.warps = rows, warps

    @cute.jit
    def __call__(self, src, prices, dst, stream):
        self.kernel(src, prices, dst).launch(
            grid=(self.n // self.warps, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, src, prices, dst):
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        start = cute.arch.block_idx()[0] * self.warps
        row = start + warp
        keys = cute.make_rmem_tensor(4, Uint32)
        other = cute.make_rmem_tensor(4, Uint32)
        values = cute.make_rmem_tensor(4, Float32)
        for i in cutlass.range_constexpr(4):
            col = lane + 32 * i
            values[i] = src[row * 128 + col]
            keys[i] = ordered_float(values[i] - prices[col])
        # Preserve the original bitonic row selection, including the fifth
        # largest key (rank four). Only the warp owning this row uses it.
        for level in cutlass.range_constexpr(7):
            width = 1 << (level + 1)
            for part in cutlass.range_constexpr(level + 1):
                distance = 1 << (level - part)
                for i in cutlass.range_constexpr(4):
                    a = keys[i]
                    if cutlass.const_expr(distance < 32):
                        b = cute.arch.shuffle_sync_bfly(a, distance)
                    else:
                        b = keys[i ^ (distance // 32)]
                    col = lane + 32 * i
                    low = ((col & width) == 0) == ((col & distance) == 0)
                    lo = min(b, a)
                    hi = max(b, a)
                    other[i] = lo if low else hi
                for i in cutlass.range_constexpr(4):
                    keys[i] = other[i]
        cutoff = cute.arch.shuffle_sync(unordered_float(keys[3]), 27)
        # Write each price-adjusted column contiguously straight from
        # shared memory, without materializing a row-major intermediate.
        mem = cutlass.memory.SmemAllocator()
        tile = mem.allocate_tensor(Float32, cute.make_layout(129 * self.warps))
        for i in cutlass.range_constexpr(4):
            tile[warp * 129 + lane + 32 * i] = values[i] - cutoff
        cute.arch.sync_threads()
        for i in cutlass.range_constexpr(4):
            tid = cute.arch.thread_idx()[0] + i * 32 * self.warps
            col = tid // self.warps
            r = tid % self.warps
            dst[col * self.n + start + r] = tile[r * 129 + col]


class Columns(ByteQuantileKernel):
    @cute.kernel
    def kernel(self, src, dst):
        col = cute.arch.block_idx()[0]
        self.select(
            src,
            dst,
            col,
            col * self.n,
            Int32(0),
            Int32(self.n),
            Int32(self.rank),
            cute.arch.thread_idx()[0],
            self.threads,
            self.items,
        )


@lru_cache(maxsize=16)
def build(n, warps, device):
    if n != 32768 or warps not in (4, 8, 16, 32):
        raise ValueError("Expected E128 at 32K tokens with four routes")

    def fake(size):
        return cute.runtime.make_fake_tensor(
            Float32, (size,), stride=(1,), assumed_align=4
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        matrix, prices = fake(128 * n), fake(128)
        op = Columns(n, 1, n // 32, 1024, True, True, True, pools=128)
        opt = "--enable-tvm-ffi --opt-level 3"
        return (
            cute.compile(Rows(n, warps), matrix, prices, matrix, stream, options=opt),
            cute.compile(op, matrix, prices, stream, options=opt),
        )


@torch.library.custom_op(
    "rtx_study::qb_columns", mutates_args=("scratch", "out"), device_types="cuda"
)
def qb_columns(
    x: torch.Tensor,
    prices: torch.Tensor,
    scratch: torch.Tensor,
    out: torch.Tensor,
    warps: int,
) -> None:
    n, e = x.shape
    if (
        e != 128
        or scratch.shape != (e, n)
        or prices.shape != out.shape
        or prices.shape != (e,)
        or any(
            t.dtype != torch.float32 or not t.is_contiguous() or t.device != x.device
            for t in (x, prices, scratch, out)
        )
    ):
        raise ValueError("Expected contiguous FP32 E128 price inputs and outputs")
    with torch.cuda.device(x.device):
        rows, columns = build(n, warps, x.device.index)
        rows(x.view(-1), prices, scratch.view(-1))
        columns(scratch.view(-1), out)


@qb_columns.register_fake
def fake(x, prices, scratch, out, warps):
    pass


def initialize(scores, k, iterations, backend, threads, *, warps):
    n, e = scores.shape
    assert (n, e, k, iterations, backend) == (32768, 128, 4, 5, "native_warp_wide")
    values = scores + hard.reference._deterministic_tie_break(
        n, e, device=scores.device, magnitude=1e-7
    )
    prices = torch.zeros(e, device=scores.device, dtype=torch.float32)
    for _ in range(iterations):
        next_prices = torch.empty_like(prices)
        scratch = values.new_empty((e, n))
        qb_columns(values, prices, scratch, next_prices, warps)
        prices = next_prices
    _, ids = hard._select_row(values - prices[None, :], k, True)
    return ids, hard.reference.assignment_loads(ids, e)
