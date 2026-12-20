"""CuTe block32 expert backward with retained gate/up and exact forward products."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mxfp8_saved import _tanh, launch, load4, load_bf4, sigmoid, store4
from .mxfp8_saved_dw import exchange, put, scale_groups, transpose_tile


@dataclass(frozen=True)
class Prepare:
    tokens: int
    experts: int
    slots: int
    top_k: int
    indexed: bool
    groups: int
    token_first: bool = False
    route_dot: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        grid = (d // 32, m // (32 * self.groups), self.experts)
        if cutlass.const_expr(self.token_first):
            grid = (grid[1], grid[0], grid[2])
        self.kernel((x, *args), m, d).launch(grid=grid, block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, args, m: Int32, d: Int32):
        x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt = args[:12]
        if cutlass.const_expr(self.route_dot):
            output, dots = args[12:]
        tile, panel, expert = cute.arch.block_idx()
        if cutlass.const_expr(self.token_first):
            panel, tile, expert = cute.arch.block_idx()
        group = panel * self.groups
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        ys = exchange(self.groups)
        if cutlass.const_expr(not self.indexed):
            xs = exchange(self.groups)
        r = warp * 4 + lane // 8
        base = expert * m * d
        for sub in cutlass.range_constexpr(self.groups):
            row = (group + sub) * 32 + r
            slot = expert * self.slots + row
            token = Int32(-1)
            weight = Float32(0.0)
            if row < self.slots:
                candidate = Int32(ids[slot])
                if candidate >= 0 and candidate < self.tokens:
                    for j in cutlass.range_constexpr(self.top_k):
                        if inverse[candidate * self.top_k + j] == slot:
                            token = candidate
                    if token >= 0:
                        weight = Float32(weights[slot])
            if tile == 0 and lane % 8 == 0:
                index[expert * m + row] = token
            col = lane % 8 * 4
            column = tile * 32 + col
            v = cute.make_rmem_tensor((4,), Float32)
            v.fill(0.0)
            original = cute.make_rmem_tensor((4,), Float32)
            original.fill(0.0)
            dot = Float32(0.0)
            if token >= 0:
                if cutlass.const_expr(self.route_dot):
                    saved = load_bf4(output, base + row * d + column)
                src = token * d + column
                if cutlass.const_expr(dy.element_type == Float32) and (dy.iterator + src).toint() % 16 == 0:
                    grad = nvvm.inline_ptx_hl(
                        "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                        write_only_types=[Float32] * 4,
                        read_only_args=[dy.iterator + src],
                    )
                    for j in cutlass.range_constexpr(4):
                        v[j] = Float32(BFloat16(grad[j] * weight))
                        if cutlass.const_expr(self.route_dot):
                            dot += grad[j] * saved[j]
                elif cutlass.const_expr(dy.element_type == BFloat16) and (dy.iterator + src).toint() % 8 == 0:
                    grad_bf = load_bf4(dy, src)
                    for j in cutlass.range_constexpr(4):
                        v[j] = Float32(BFloat16(grad_bf[j] * weight))
                        if cutlass.const_expr(self.route_dot):
                            dot += grad_bf[j] * saved[j]
                else:
                    for j in cutlass.range_constexpr(4):
                        raw = Float32(dy[src + j])
                        v[j] = Float32(BFloat16(raw * weight))
                        if cutlass.const_expr(self.route_dot):
                            dot += raw * saved[j]
                if cutlass.const_expr(not self.indexed):
                    if (x.iterator + src).toint() % 8 == 0:
                        orig = load_bf4(x, src)
                        for j in cutlass.range_constexpr(4):
                            original[j] = orig[j]
                    else:
                        for j in cutlass.range_constexpr(4):
                            original[j] = Float32(x[src + j])
            if cutlass.const_expr(self.route_dot):
                for shift in cutlass.range_constexpr(3):
                    dot += cute.arch.shuffle_sync_bfly(dot, 1 << shift)
                if lane % 8 == 0:
                    dots[(expert * m + row) * (d // 32) + tile] = dot
            idx = base + row * d + column
            store4(v, y, sy, idx, idx // 32, lane)
            put(ys, r, col, v, sub)
            if cutlass.const_expr(not self.indexed):
                put(xs, r, col, original, sub)
        cute.arch.sync_threads()
        transpose_tile(ys, yt, syt, base, tile * 32, group, m, False, self.groups)
        if cutlass.const_expr(not self.indexed):
            transpose_tile(xs, xt, sxt, base, tile * 32, group, m, False, self.groups)


@dataclass(frozen=True)
class Derivative:
    experts: int
    packed: bool
    groups: int
    dense_product: bool = False
    situ: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, h: Int32, stream):
        grid = (h // 32, m // (32 * self.groups), self.experts)
        self.kernel((x, *args), m, h).launch(grid=grid, block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, args, m: Int32, h: Int32):
        dh, gu, sgu, p, s, dp, sdp, dpt, sdpt, pt, spt = args
        tile, panel, expert = cute.arch.block_idx()
        group = panel * self.groups
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        gs, us, hs = exchange(self.groups), exchange(self.groups), exchange(self.groups)
        base = expert * m * h
        r = warp * 4 + lane // 8
        for sub in cutlass.range_constexpr(self.groups):
            row = expert * m + (group + sub) * 32 + r
            col = lane % 8 * 4
            column = tile * 32 + col
            idx = row * h + column
            offset = row * 2 * h + column
            if cutlass.const_expr(self.packed):
                g = load4(gu, sgu, offset, True)
                u = load4(gu, sgu, offset + h, True)
            else:
                # These are aligned private buffers from the gate/up GEMM.
                g = load_bf4(gu, offset)
                u = load_bf4(gu, offset + h)
            dg = cute.make_rmem_tensor((4,), Float32)
            du = cute.make_rmem_tensor((4,), Float32)
            grads = load_bf4(dh, idx)
            for j in cutlass.range_constexpr(4):
                gate, up = g[j], u[j]
                grad = grads[j]
                sig = sigmoid(gate)
                if cutlass.const_expr(self.situ):
                    tg, tu = _tanh(gate * 0.25), _tanh(up * 0.04)
                    act = 4.0 * tg * sig
                    da = (1.0 - tg * tg) * sig + act * (1.0 - sig)
                    dg[j] = Float32(BFloat16(grad * (25.0 * tu) * da))
                    du[j] = Float32(BFloat16(grad * act * (1.0 - tu * tu)))
                else:
                    dg[j] = Float32(BFloat16(grad * up * sig * (1.0 + gate * (1.0 - sig))))
                    du[j] = Float32(BFloat16(grad * (gate * sig)))
            store4(dg, dp, sdp, offset, offset // 32, lane)
            store4(du, dp, sdp, offset + h, (offset + h) // 32, lane)
            put(gs, r, col, dg, sub)
            put(us, r, col, du, sub)
            if cutlass.const_expr(self.dense_product):
                put(hs, r, col, load_bf4(p, idx), sub)
            else:
                put(hs, r, col, load4(p, s, idx, True), sub)
        cute.arch.sync_threads()
        transpose_tile(gs, dpt, sdpt, base * 2, tile * 32, group, m, False, self.groups)
        transpose_tile(us, dpt, sdpt, base * 2 + m * h, tile * 32, group, m, False, self.groups)
        transpose_tile(hs, pt, spt, base, tile * 32, group, m, False, self.groups)


def compile_prepare(n, d, e, c, k, capacity, indexed, route_dot=False):
    # Non-indexed routing also stages X. Cap the combined tiles at 16 KiB.
    groups = min(4 if indexed else 2, scale_groups(capacity))
    op = Prepare(n, e, c, k, indexed, groups, indexed and groups > 1, route_dot)

    def run(x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt, *extra):
        launch(op, capacity, d, x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt, *extra)

    return run


def compile_derivative(e, capacity, h, packed, dense_product=False, situ=False):
    # Three shared operands. Two groups fit in 24 KiB.
    groups = min(2, scale_groups(capacity))
    op = Derivative(e, packed, groups, dense_product, situ)

    def run(dh, gu, sgu, p, s, dp, sdp, dpt, sdpt, pt, spt):
        launch(op, capacity, h, dh, gu, sgu, p, s, dp, sdp, dpt, sdpt, pt, spt)

    return run
