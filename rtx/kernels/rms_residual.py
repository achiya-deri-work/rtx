"""D768 expert combine and RMSNorm with a warp-local adjoint."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, cute

from .mx_attention_cute import _fp4, _sum
from .mxfp8_saved import load_bf4, store_bf4


@dataclass(frozen=True)
class ResidualGrad:
    rows: int
    warps: int

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.kernel(x, *args).launch(
            grid=(m // (self.rows * self.warps), 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, w, inv, dy, skip, dx, partial, branch):
        lane = cute.arch.lane_idx()
        block = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        grad = cute.make_rmem_tensor((6, 4), Float32)
        grad.fill(0.0)
        weight = cute.make_rmem_tensor((6, 4), Float32)
        for i in cutlass.range_constexpr(6):
            values = _fp4(w, i * 128 + lane * 4)
            for j in cutlass.range_constexpr(4):
                weight[i, j] = values[j]
        for r in cutlass.range(0, self.rows, unroll=1):
            row = block + r * cute.arch.grid_dim()[0] * self.warps
            scale = inv[row]
            u = cute.make_rmem_tensor((6, 4), Float32)
            g = cute.make_rmem_tensor((6, 4), Float32)
            skip_values = cute.make_rmem_tensor((6, 4), Float32)
            dot = Float32(0.0)
            for i in cutlass.range_constexpr(6):
                idx = row * 768 + i * 128 + lane * 4
                # The long-row schedule has fewer resident warps. Issue
                # the bypass read alongside x and dy before the warp dot.
                if cutlass.const_expr(self.rows == 16):
                    early = load_bf4(skip, idx)
                    for j in cutlass.range_constexpr(4):
                        skip_values[i, j] = early[j]
                a = load_bf4(x, idx)
                b = load_bf4(dy, idx)
                for j in cutlass.range_constexpr(4):
                    u[i, j] = a[j] * scale
                    g[i, j] = b[j] * weight[i, j]
                    grad[i, j] += b[j] * u[i, j]
                    dot += u[i, j] * g[i, j]
            for j in cutlass.range_constexpr(5):
                dot += cute.arch.shuffle_sync_bfly(dot, 16 >> j)
            for i in cutlass.range_constexpr(6):
                idx = row * 768 + i * 128 + lane * 4
                if cutlass.const_expr(self.rows != 16):
                    bypass = load_bf4(skip, idx)
                v = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    residual = skip_values[i, j] if cutlass.const_expr(self.rows == 16) else bypass[j]
                    v[j] = residual + (g[i, j] - (u[i, j] * (1.0 / 768)) * dot) * scale
                    if cutlass.const_expr(branch.element_type == Float32):
                        branch[idx + j] = v[j]
                store_bf4(dx, idx, v)
        for i in cutlass.range_constexpr(6):
            for j in cutlass.range_constexpr(4):
                partial[block * 768 + i * 128 + lane * 4 + j] = grad[i, j]


@dataclass(frozen=True)
class CombineNorm:
    """Four routed BF16 rows, FP32 weighted sum and skip, then D768 RMSNorm."""

    warps: int
    lanes: int = 32
    eps: float = 1e-5
    ordered: bool = False

    def __post_init__(self):
        if self.ordered and self.lanes != 32:
            raise ValueError("Ordered D768 RMSNorm requires one warp per row")

    @cute.jit
    def column(self, lane, i: cutlass.Constexpr):
        if cutlass.const_expr(self.ordered):
            return (i // 2) * 256 + lane * 8 + (i % 2) * 4
        return (i * self.lanes + lane) * 4

    @cute.jit
    def ordered_sum(self, values):
        # Torch 2.15 Inductor reduces three 8-wide vectors per lane.
        # Sum even and odd columns independently before the warp tree.
        totals = cute.make_rmem_tensor((2,), Float32)
        for j in cutlass.range_constexpr(2):
            partial = cute.make_rmem_tensor((6,), Float32)
            for i in cutlass.range_constexpr(6):
                a, b = values[i, j], values[i, j + 2]
                partial[i] = a * a + b * b
            lo = (partial[0] + partial[1]) + (partial[2] + partial[3])
            totals[j] = lo + (partial[4] + partial[5])
        ss = totals[0] + totals[1]
        for i in cutlass.range_constexpr(5):
            ss += cute.arch.shuffle_sync_bfly(ss, 16 >> i)
        return ss

    @cute.jit
    def __call__(self, source, args, rows: Int32, width: Int32, stream):
        self.kernel(source, *args).launch(
            grid=(rows // (32 * self.warps // self.lanes), 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, source, inverse, weights, skip, gain, z, normalized, inv):
        chunks = cutlass.const_expr(192 // self.lanes)
        tid = cute.arch.thread_idx()[0]
        lane = tid % self.lanes
        warp = cute.arch.warp_idx()
        row = (cute.arch.block_idx()[0] * self.warps * 32 + tid) // self.lanes
        slot = Int32(-1)
        weight = Float32(0.0)
        if cute.arch.lane_idx() < 4:
            original = inverse[row * 4 + cute.arch.lane_idx()]
            if original >= 0 and original < cute.size(weights):
                slot = Int32(original)
                weight = weights[slot]
        accum = cute.make_rmem_tensor((chunks, 4), Float32)
        accum.fill(0.0)
        for rank in cutlass.range_constexpr(4):
            expert_row = cute.arch.shuffle_sync(slot, rank)
            factor = cute.arch.shuffle_sync(weight, rank)
            if expert_row >= 0:
                for i in cutlass.range_constexpr(chunks):
                    col = self.column(lane, i)
                    values = load_bf4(source, expert_row * 768 + col)
                    for j in cutlass.range_constexpr(4):
                        accum[i, j] += values[j] * factor
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(chunks):
            idx = row * 768 + self.column(lane, i)
            residual = load_bf4(skip, idx)
            values = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                value = Float32(BFloat16(residual[j] + accum[i, j]))
                values[j] = value
                accum[i, j] = value
                if cutlass.const_expr(not self.ordered):
                    ss += value * value
            store_bf4(z, idx, values)
        if cutlass.const_expr(self.ordered):
            ss = self.ordered_sum(accum)
        else:
            ss = _sum(ss, 32)
        if cutlass.const_expr(self.lanes > 32):
            shared = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout((self.warps,))
            )
            if cute.arch.lane_idx() == 0:
                shared[warp] = ss
            cute.arch.sync_threads()
            ss = Float32(0.0)
            for w in cutlass.range_constexpr(self.lanes // 32):
                ss += shared[tid // self.lanes * (self.lanes // 32) + w]
        scale = cute.math.rsqrt(ss * (1.0 / 768) + self.eps, fastmath=True)
        if lane == 0:
            inv[row] = scale
        for i in cutlass.range_constexpr(chunks):
            col = self.column(lane, i)
            w4 = _fp4(gain, col)
            result = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                result[j] = accum[i, j] * scale * w4[j]
            store_bf4(normalized, row * 768 + col, result)
