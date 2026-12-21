"""MXFP8 backward scheduling for NVFP4 routed experts."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, cute

from .mxfp8_moe_saved import Prepare, checked_token
from .mxfp8_saved import launch


@dataclass(frozen=True)
class RouteFromIndex:
    width: int
    slots: int
    capacity: int
    warps: int = 4
    tokens: int = 0
    top_k: int = 0
    experts: int = 0
    panel: int = 0

    @cute.jit
    def __call__(self, dy, args, rows: Int32, d: Int32, stream):
        self.kernel(dy, args, Int32(0)).launch(
            grid=(rows // self.warps, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, dy, args, first_row: Int32):
        index, out, grad = args[:3]
        row = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        if cutlass.const_expr(self.panel > 0):
            # Neighbouring slots across experts often reference the same token range.
            row += first_row
            outer = row // self.panel
            start = (outer % self.experts) * self.capacity
            row = start + (outer // self.experts) * self.panel + row % self.panel
        if cutlass.const_expr(self.tokens > 0):
            ids, inverse = args[3:]
            token = checked_token(ids, inverse, row, self.tokens, self.top_k)
            if cute.arch.lane_idx() == 0:
                index[row] = token
        else:
            token = index[row]
        lane = cute.arch.lane_idx()
        total = Float32(0.0)
        # Preserve the original warp reduction order and expose independent loads.
        if token >= 0:
            for i in cutlass.range_constexpr(self.width // 32):
                col = i * 32 + lane
                total += Float32(dy[token * self.width + col]) * Float32(
                    out[row * self.width + col]
                )
        for j in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, 16 >> j)
        if lane == 0 and row % self.capacity < self.slots:
            grad[row // self.capacity * self.slots + row % self.capacity] = total


@dataclass(frozen=True)
class RoutePanels:
    """Consume a panel's checked indices and dY before moving to the next panel."""

    route: RouteFromIndex
    pack: Prepare

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        dy, ids, inverse, weights, index, out, grad, *packed = args
        rows = cutlass.const_expr(self.pack.panel_rows)
        slots = cutlass.const_expr(self.pack.experts * rows)
        tiles = cutlass.const_expr(rows // (32 * self.pack.groups))
        # A launch boundary publishes the complete index panel. The route
        # and pack kernels keep their own warp geometry and reduction order.
        for panel in cutlass.range(self.pack.slots // rows, unroll=1):
            self.route.kernel(dy, (index, out, grad, ids, inverse), panel * slots).launch(
                grid=(slots // self.route.warps, 1, 1), block=(32 * self.route.warps, 1, 1), stream=stream
            )
            self.pack.kernel((x, dy, ids, inverse, weights, index, *packed), m, d, panel).launch(
                grid=(d // 32 * tiles, self.pack.experts, 1), block=(256, 1, 1), stream=stream
            )


def compile_route_panels(n, d, e, c, k):
    if (d, e, k) != (768, 60, 4) or c not in (1024, 2048) or n * k != e * c:
        raise ValueError("Expected full D768 top-4 expert panels")
    op = RoutePanels(
        RouteFromIndex(d, c, c, tokens=n, top_k=k, experts=e, panel=128),
        Prepare(n, e, c, k, False, 2, reuse_index=True, panel_rows=256),
    )

    def run(x, *args):
        launch(op, c, d, x, *args)

    return run


def compile_route_from_index(e, d, c, capacity, tokens=0, top_k=0, panel=0):
    if panel and (panel < 1 or not tokens or capacity % panel):
        raise ValueError("Expected whole slot panels with a validated token index")
    if tokens and (c != capacity or top_k <= 0):
        raise ValueError("Route-first packing requires unpadded physical slots")
    op = RouteFromIndex(d, c, capacity, tokens=tokens, top_k=top_k, experts=e, panel=panel)

    def run(dy, index, out, grad, *metadata):
        launch(op, e * capacity, d, dy, index, out, grad, *metadata)

    return run
