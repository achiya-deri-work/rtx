"""CuTe block32 expert backward with retained gate/up and exact forward products."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mxfp8_saved import _tanh, launch, load4, load_bf4, sigmoid, store4
from .mxfp8_saved_dw import exchange, put, scale_groups, transpose_tile


@cute.jit
def checked_token(ids, inverse, slot, tokens: cutlass.Constexpr, top_k: cutlass.Constexpr):
    candidate = Int32(ids[slot])
    token = Int32(-1)
    if candidate >= 0 and candidate < tokens:
        for j in cutlass.range_constexpr(top_k):
            if inverse[candidate * top_k + j] == slot:
                token = candidate
    return token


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
    reuse_index: bool = False
    stripe: int = 0
    panel_rows: int = 0

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        grid = (d // 32, m // (32 * self.groups), self.experts)
        if cutlass.const_expr(self.panel_rows > 0):
            # Finish all feature tiles for a 256-slot panel across experts
            # while the selected tokens' dY and X rows are still in L2.
            grid = (d // 32 * (self.panel_rows // (32 * self.groups)), self.experts, m // self.panel_rows)
        elif cutlass.const_expr(self.stripe > 0):
            # Sweep a few feature tiles across experts before advancing.
            # The same token's X and dY are shared across its selected slots.
            grid = (self.stripe * grid[1], grid[2], grid[0] // self.stripe)
        if cutlass.const_expr(self.token_first):
            grid = (grid[1], grid[0], grid[2])
        self.kernel((x, *args), m, d, Int32(0)).launch(grid=grid, block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, args, m: Int32, d: Int32, first_panel: Int32):
        x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt = args[:12]
        if cutlass.const_expr(self.route_dot):
            output, dots = args[12:]
        tile, panel, expert = cute.arch.block_idx()
        if cutlass.const_expr(self.token_first):
            panel, tile, expert = cute.arch.block_idx()
        if cutlass.const_expr(self.panel_rows > 0):
            linear, expert, chunk = cute.arch.block_idx()
            tile = linear % (d // 32)
            panel = (first_panel + chunk) * (self.panel_rows // (32 * self.groups)) + linear // (d // 32)
        elif cutlass.const_expr(self.stripe > 0):
            linear, expert, stripe = cute.arch.block_idx()
            tile = stripe * self.stripe + linear % self.stripe
            panel = linear // self.stripe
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
            if cutlass.const_expr(self.reuse_index):
                token = index[expert * m + row]
            else:
                if row < self.slots:
                    token = checked_token(ids, inverse, slot, self.tokens, self.top_k)
                if tile == 0 and lane % 8 == 0:
                    index[expert * m + row] = token
            if token >= 0:
                weight = Float32(weights[slot])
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
    prepared_product: bool = False
    recompute_product: bool = False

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
        gs, us = exchange(self.groups), exchange(self.groups)
        if cutlass.const_expr(not self.prepared_product):
            hs = exchange(self.groups)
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
            if cutlass.const_expr(self.recompute_product):
                product = cute.make_rmem_tensor((4,), Float32)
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
                    if cutlass.const_expr(self.recompute_product):
                        # Match Inductor's FP32 SiLU division before the BF16
                        # store. Multiplying by sig can cross BF16 midpoints.
                        act = nvvm.inline_ptx_hl(
                            "div.full.f32 {$w0}, {$r0}, {$r1};",
                            write_only_types=[Float32],
                            read_only_args=[gate, Float32(1.0) + cute.exp(-gate)],
                        )
                        product[j] = Float32(BFloat16(act * up))
            store4(dg, dp, sdp, offset, offset // 32, lane)
            store4(du, dp, sdp, offset + h, (offset + h) // 32, lane)
            put(gs, r, col, dg, sub)
            put(us, r, col, du, sub)
            if cutlass.const_expr(not self.prepared_product):
                if cutlass.const_expr(self.recompute_product):
                    put(hs, r, col, product, sub)
                elif cutlass.const_expr(self.dense_product):
                    put(hs, r, col, load_bf4(p, idx), sub)
                else:
                    put(hs, r, col, load4(p, s, idx, True), sub)
        cute.arch.sync_threads()
        transpose_tile(gs, dpt, sdpt, base * 2, tile * 32, group, m, False, self.groups)
        transpose_tile(us, dpt, sdpt, base * 2 + m * h, tile * 32, group, m, False, self.groups)
        if cutlass.const_expr(not self.prepared_product):
            transpose_tile(hs, pt, spt, base, tile * 32, group, m, False, self.groups)


def compile_prepare(n, d, e, c, k, capacity, indexed, route_dot=False, reuse_index=False, stripe=0):
    if stripe and (stripe < 1 or d % (32 * stripe) or indexed or not reuse_index):
        raise ValueError("Feature stripes require full tiles and a prepared index")
    # Non-indexed routing also stages X. Cap the combined tiles at 16 KiB.
    groups = min(4 if indexed else 2, scale_groups(capacity))
    panel_rows = 0
    # At 1024 slots the existing two-group stripes win in the training graph.
    if (
        stripe == 4
        and not route_dot
        and c == capacity
        and (n, d, e, c, k) == (30720, 768, 60, 2048, 4)
    ):
        groups, panel_rows = 1, 256
    op = Prepare(n, e, c, k, indexed, groups, indexed and groups > 1, route_dot, reuse_index, stripe, panel_rows)

    def run(x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt, *extra):
        launch(op, capacity, d, x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt, *extra)

    return run


def compile_derivative(e, capacity, h, packed, dense_product=False, situ=False,
                       prepared_product=False, recompute_product=False):
    if recompute_product and (packed or situ or prepared_product or not dense_product):
        raise ValueError("Recomputing SwiGLU requires saved BF16 gate and up")
    # Three shared operands. Two groups fit in 24 KiB.
    groups = min(2, scale_groups(capacity))
    op = Derivative(e, packed, groups, dense_product, situ, prepared_product, recompute_product)

    def run(dh, gu, sgu, p, s, dp, sdp, dpt, sdpt, pt, spt):
        launch(op, capacity, h, dh, gu, sgu, p, s, dp, sdp, dpt, sdpt, pt, spt)

    return run
