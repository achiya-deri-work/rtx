"""Screen a late input scan against joint reduction of input and weight peaks."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx import experimental_situ_moe as moe
from rtx.experimental_situ_step import _published_peaks_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import Peaks
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_overlap import BlockMaxOverlap
from rtx.kernels.situ_square_weights import StreamingSquareWeights


@dataclass(frozen=True)
class LateScan(BlockMaxOverlap):
    stage: str
    scatter: WarpScatter

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        _g, _w, r, f, gp, wp = args[:6]
        self.reduce(gp, wp, f).launch(
            grid=(self.peaks.weight_chunks // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.pack_scan(x, args).launch(
            grid=(3 * self.packs + self.tokens // 16, 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )
        self.scatter.scatter(x, (f, r, *args[16:]), m).launch(
            grid=(self.tokens * self.peaks.k // 1024, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def reduce(self, gp, wp, f):
        i = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        dst = Int32(1)
        value = Float32(0)
        if i < self.peaks.gate_chunks:
            value = self.peaks.peak(gp, i, 256)
        else:
            value = self.peaks.peak(wp, i - self.peaks.gate_chunks, 256)
            dst = Int32(3)
        if i == 0 and lane == 0:
            f[2] = Float32(1 / 16)
        if lane == 0:
            factor = cute.arch.fmax(value, Float32(1e-20), nan=True) * Float32(1 / 1536)
            nvvm.inline_ptx_hl(
                "red.global.max.u32 [{$r0}], {$r1};",
                read_only_args=[f.iterator + dst, factor.bitcast(Int32)],
            )

    @cute.kernel
    def pack_scan(self, x, args):
        g, w, r, f = args[:4]
        block = cute.arch.block_idx()[0]
        count = self.tokens // 16
        if cutlass.const_expr(self.stage == "late"):
            pos = block - 3 * self.packs
            weight = block
        elif cutlass.const_expr(self.stage == "middle"):
            pos = block - self.packs
            weight = block
            if pos >= count:
                weight = block - count
                pos = Int32(-1)
        else:
            a, b = self.partition(block, count, 3 * self.packs + count)
            pos = Int32(-1)
            if a != b:
                pos = a
            weight = block - a
        if pos >= 0:
            self.publish(x, g, r, f, pos * 16 + cute.arch.warp_idx(), 1)
        elif weight < self.packs:
            self.down.pack_block(w, args[11:16], self.packs - 1 - weight)
        else:
            self.gate.pack_block(g, args[6:11], 3 * self.packs - 1 - weight)


@torch.library.custom_op(
    "rtx_study::published_late", mutates_args=(), device_types="cuda"
)
def prepare(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    gp: torch.Tensor,
    wp: torch.Tensor,
    inverse: torch.Tensor,
    dx: int,
    panel: int,
    stage: str,
    compiled: bool,
) -> list[torch.Tensor]:
    n, d = x.shape
    e = g.shape[0]
    assert (e, n, d) in ((128, 8192, 768), (64, 4096, 1024))
    assert (
        g.shape == (e, 256, d)
        and w.shape == (e, d, 128)
        and inverse.shape == (n, 4 if e == 128 else 8)
    )
    assert inverse.dtype == torch.int64 and all(
        t.device == x.device and t.is_contiguous() for t in (g, w, inverse)
    )
    assert all(
        t.dtype == torch.bfloat16 and t.data_ptr() % 16 == 0 for t in (x, g, w, gp, wp)
    )
    assert all(
        p == 0 or (p >= 128 and d % p == 0 and p % 128 == 0) for p in (panel, dx)
    )
    _published_peaks_fake(x, gp, wp, e, compiled)
    out = fake(x, g, w, gp, wp, inverse, dx, panel, stage, compiled)
    op = LateScan(
        StreamingSquareWeights(256, d, True, True, dx),
        StreamingSquareWeights(d, 128, False, True, panel),
        Peaks(d, 128, e * d, 0.5, compiled, True, e, published=True),
        n,
        False,
        True,
        2048,
        stage,
        WarpScatter(d, inverse.shape[1]),
    )
    r, f = out[:2]
    f.zero_()
    launch(
        op,
        n,
        d,
        x,
        g,
        w,
        r,
        f,
        gp,
        wp,
        f[1:2],
        *out[2:6],
        f[3:],
        *out[6:10],
        inverse,
        *out[10:],
    )
    return out


@prepare.register_fake
def fake(x, g, w, gp, wp, inverse, dx, panel, stage, compiled):
    return moe._overlap_square_fake(
        x, g, w, dx, panel, False, True, 2048, compiled, inverse=inverse
    )
