"""D768 RMSNorm backward with one warp per row and register-local dGamma."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, cute

from .mx_attention_cute import _fp4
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
            dot = Float32(0.0)
            for i in cutlass.range_constexpr(6):
                idx = row * 768 + i * 128 + lane * 4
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
                bypass = load_bf4(skip, idx)
                v = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    v[j] = bypass[j] + (g[i, j] - (u[i, j] * (1.0 / 768)) * dot) * scale
                    if cutlass.const_expr(branch.element_type == Float32):
                        branch[idx + j] = v[j]
                store_bf4(dx, idx, v)
        for i in cutlass.range_constexpr(6):
            for j in cutlass.range_constexpr(4):
                partial[block * 768 + i * 128 + lane * 4 + j] = grad[i, j]
