"""MXFP8 backward scheduling for NVFP4 routed experts."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, cute

from .mxfp8_saved import launch


@dataclass(frozen=True)
class RouteFromIndex:
    width: int
    slots: int
    capacity: int
    warps: int = 4

    @cute.jit
    def __call__(self, dy, args, rows: Int32, d: Int32, stream):
        self.kernel(dy, *args).launch(
            grid=(rows // self.warps, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, dy, index, out, grad):
        row = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        token = index[row]
        lane = cute.arch.lane_idx()
        total = Float32(0.0)
        # Prepare already checked inverse membership, including padded slots.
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


def compile_route_from_index(e, d, c, capacity):
    op = RouteFromIndex(d, c, capacity)

    def run(dy, index, out, grad):
        launch(op, e * capacity, d, dy, index, out, grad)

    return run
