"""Dynamic H128 preparation with a shared row and weight scan."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, cute

from .situ_eden_peaks import _warp_max
from .situ_overlap import CompactScan


@dataclass(frozen=True)
class JointBanks(CompactScan):
    """Keep one partial per scan CTA. All operands use the current batch.

    A separate three-block reduction is cheap on large inputs. Alternatively
    each pack CTA reduces just its own operand's partials. That removes the
    three-block grid and its launch dependency, at the cost of repeated reads.
    """

    local: bool = False

    @property
    def partials(self):
        return self.x_groups + 3 * self.groups

    def __post_init__(self):
        if (
            self.peaks.h != 128
            or self.tokens % 128
            or self.peaks.k % 256
            or self.warps not in (8, 16)
            or self.width not in (1024, 2048)
            or self.peaks.o * 128 % (self.width * self.warps)
            or (not self.local and self.groups % 4)
        ):
            raise ValueError("Invalid joint bank scan geometry")

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.scan_all(x, args).launch(
            grid=(self.partials, 1, 1), block=(self.warps * 32, 1, 1), stream=stream
        )
        total = self.tokens * self.peaks.k // 4096 + 3 * self.tiles
        if cutlass.const_expr(self.local):
            self.local_pack(x, args, m).launch(
                grid=(total, 1, 1), block=(512, 1, 1), stream=stream
            )
        else:
            self.reduce_all(args[4], args[3]).launch(
                grid=(3, 1, 1), block=(256, 1, 1), stream=stream
            )
            self.prepare_all(x, args, m).launch(
                grid=(total, 1, 1), block=(512, 1, 1), stream=stream
            )

    @cute.kernel
    def local_pack(self, x, args, m: Int32):
        g, w, r, f, partial = args[:5]
        b = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        warp = cute.arch.warp_idx()
        count = self.tokens * self.peaks.k // 4096
        a, end = self.partition(b, count, count + 3 * self.tiles)
        block = b - a
        # All 16 warps reduce the same operand. No CTA waits for another.
        # Exactly one CTA per operand also publishes its scale for the GEMMs.
        lo, hi = Int32(0), Int32(self.x_groups)
        slot, first = Int32(0), a == 0
        if a == end:
            lo, hi = Int32(self.x_groups), Int32(self.x_groups + 2 * self.groups)
            slot, first = Int32(1), block == 0
            if block >= 2 * self.tiles:
                lo, hi = Int32(self.x_groups + 2 * self.groups), Int32(self.partials)
                slot, first = Int32(3), block == 2 * self.tiles
        bits = Int32(0)
        for i in cutlass.range(lo + tid, hi, 512):
            bits = cutlass.max(bits, partial[i].bitcast(Int32) & 0x7FFFFFFF)
        bits = _warp_max(bits)
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(16)
        )
        if tid % 32 == 0:
            scratch[warp] = bits
        cute.arch.sync_threads()
        scale = self.factor(_warp_max(scratch[tid % 16]))
        if first & (tid == 0):
            f[slot] = scale
            if slot == 0:
                f[2] = Float32(1 / 16)
        outer = cute.make_rmem_tensor(1, Float32)
        outer[0] = scale
        if a != end:
            self.scatter.scatter_warp(x, (outer, r, *args[15:]), m, a * 16 + warp)
        elif block < 2 * self.tiles:
            self.gate.pack_block(g, (outer, *args[6:10]), block)
        else:
            self.down.pack_block(w, (outer, *args[11:15]), block - 2 * self.tiles)
