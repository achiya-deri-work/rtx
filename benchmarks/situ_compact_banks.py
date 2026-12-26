"""Experimental three-source scale scan for dynamic E32 SiTU preparation.

Eight warps -> eight rows or eight weight chunks -> one private FP32 partial.
All CTA lanes synchronize before reading those eight values. No reuse.
Scan completion -> independent factor reduction -> one grid of scatter and
weight tiles. In the two-launch variant, each pack CTA reduces its own factor
from the completed partials instead. No other CTA reads the four global
factor stores until the first GEMM. The packed layouts and stores are inherited.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
from cutlass import Float32, Int32, cute

from rtx.kernels import situ_overlap as base
from rtx.kernels.situ_eden_peaks import _warp_max


@dataclass(frozen=True)
class Replicate(base.CompactScan):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.scan_all(x, args).launch(
            grid=(self.x_groups + 3 * self.groups, 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )
        self.prepare_all(x, args, m).launch(
            grid=(self.tokens * self.peaks.k // 4096 + 3 * self.tiles, 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    @cute.jit
    def local(
        self,
        p,
        f,
        base_idx: cutlass.Constexpr,
        size: cutlass.Constexpr,
        dst: cutlass.Constexpr,
        block,
    ):
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        bits = Int32(0)
        for j in cutlass.range_constexpr((size + 511) // 512):
            i = tid + 512 * j
            if i < size:
                bits = cutlass.max(bits, p[base_idx + i].bitcast(Int32))
        bits = _warp_max(bits)
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(16)
        )
        if lane == 0:
            scratch[tid // 32] = bits
        cute.arch.sync_threads()
        peak = _warp_max(scratch[lane % 16])
        result = cute.make_rmem_tensor(1, Float32)
        result[0] = self.factor(peak)
        if (block == 0) & (tid == 0):
            f[dst] = result[0]
            if cutlass.const_expr(dst == 0):
                f[2] = Float32(1 / 16)
        return result

    @cute.kernel
    def prepare_all(self, x, args, m: Int32):
        g, w, r, f, p = args[:5]
        b = cute.arch.block_idx()[0]
        count = self.tokens * self.peaks.k // 4096
        a, end = self.partition(b, count, count + 3 * self.tiles)
        block = b - a
        if a != end:
            sx = self.local(p, f, 0, self.x_groups, 0, a)
            self.scatter.scatter_warp(
                x, (sx, r, *args[15:]), m, a * 16 + cute.arch.warp_idx()
            )
        elif block < 2 * self.tiles:
            sg = self.local(p, f, self.x_groups, 2 * self.groups, 1, block)
            self.gate.pack_block(g, (sg, *args[6:10]), block)
        else:
            down = block - 2 * self.tiles
            sw = self.local(p, f, self.x_groups + 2 * self.groups, self.groups, 3, down)
            self.down.pack_block(w, (sw, *args[11:15]), down)


@contextmanager
def use(width, warps, replicate):
    calls = []

    def make(*args):
        cls = Replicate if replicate else base.CompactScan
        op = cls(*args, width=width, warps=warps)
        calls.append(op.tokens)
        return op

    with patch.object(base, "ScatterOverlap", make):
        yield calls
    if not calls:
        raise RuntimeError("Compact preparation was bypassed")
