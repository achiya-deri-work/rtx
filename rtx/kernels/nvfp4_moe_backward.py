"""MXFP8 backward scheduling for NVFP4 routed experts."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, cute

from .mxfp8_moe_saved import checked_token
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
        self.kernel(dy, args).launch(
            grid=(rows // self.warps, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, dy, args):
        index, out, grad = args[:3]
        row = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        if cutlass.const_expr(self.panel > 0):
            # Neighbouring slots across experts often reference the same token range.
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


def compile_route_from_index(e, d, c, capacity, tokens=0, top_k=0, panel=0):
    if panel and (panel < 1 or not tokens or capacity % panel):
        raise ValueError("Expected whole slot panels with a validated token index")
    if tokens and (c != capacity or top_k <= 0):
        raise ValueError("Route-first packing requires unpadded physical slots")
    op = RouteFromIndex(d, c, capacity, tokens=tokens, top_k=top_k, experts=e, panel=panel)

    def run(dy, index, out, grad, *metadata):
        launch(op, e * capacity, d, dy, index, out, grad, *metadata)

    return run
