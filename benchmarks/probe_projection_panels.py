"""Repartition K512 MMA work across warps, using a bounded BF16 exchange ring.

A warp owns 8/wm x 8/wn panels. Each consecutive pair of N8 fragments
makes a single 16x16 stmatrix panel. A warp barrier before slot reuse
orders all reads. No other warp addresses the slot.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_turns as turns

lane = turns.lane
live = turns.live
BASE = (4, 2, 2, 2, 2, 8, 0)


class Panels(lane.WarpProjection):
    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        tid = cute.arch.lane_idx()
        sm = partials.iterator + cute.arch.warp_idx() * self.slots * 128
        rows = 8 // self.mma_warp_shape[0]
        cols = 8 // self.mma_warp_shape[1]
        for panel in cutlass.range_constexpr(rows * cols):
            pos = (panel // rows) * 8 * rows + (panel % rows) * 4
            pairs = cute.make_rmem_tensor(4, Uint32)
            for j in cutlass.range_constexpr(4):
                p = pos + j % 2 * 2 + j // 2 * 4 * rows
                x, y = acc[p], acc[p + 1]
                if cutlass.const_expr(self.pair):
                    x, y = nvvm.inline_ptx_hl(
                        "{.reg .b64 a,b; mov.b64 a, {{$r0}, {$r1}}; "
                        "mov.b64 b, 0x3700000037000000; mul.rn.f32x2 a,a,b; mov.b64 {{$w0}, {$w1}}, a;}",
                        write_only_types=[Float32, Float32],
                        read_only_args=[x, y],
                    )
                else:
                    x, y = x * Float32(1 / 131072), y * Float32(1 / 131072)
                pairs[j] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                    write_only_types=[Uint32],
                    read_only_args=[x, y],
                )
            if cutlass.const_expr(panel >= self.slots):
                cute.arch.sync_warp()
            base = sm + (panel % self.slots) * 128
            nvvm.inline_ptx_hl(
                "stmatrix.sync.aligned.m8n8.x4.shared.b16 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[
                    (base + (tid ^ ((tid >> 2) & 4)) * 4).toint(),
                    pairs[0],
                    pairs[1],
                    pairs[2],
                    pairs[3],
                ],
            )
            cute.arch.sync_warp()
            if tid < 16:
                row = tile[0] * 128 + coords[pos][0] - tid // 4 + tid
                col = tile[1] * 128 + coords[pos][1] - tid % 4 * 2
                a = self.read_vector(base + tid * 4)
                b = self.read_vector(base + ((tid ^ 4) + 16) * 4)
                nvvm.inline_ptx_hl(
                    "st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
                    read_only_args=[out.iterator + row * self.n + col, *a, *b],
                )


def plans():
    yield BASE
    for m, n in [(4, 2), (2, 4), (4, 4), (8, 2)]:
        count = 64 // (m * n)
        for stages, slots in [(2, count), (2, 2), (3, count), (4, 2)]:
            for pair in (0, 1):
                spec = (m, n, stages, 2, 2, slots, pair)
                if spec != BASE:
                    yield spec


def build(spec):
    if spec == BASE:
        return FrontPack(512, True), lane.gemm(2)
    m, n, stages, stripe, loaders, slots, pair = spec
    cls = type(
        "PanelVariant",
        (Panels,),
        {"slots": slots, "pair": bool(pair), "glu_scratch_elems": m * n * slots * 128},
    )
    return FrontPack(512, True), lane.probe.compile_variant(
        m, n, stages, 64, 64, 2, stripe, 1, kernel=cls, loader_warps=loaders
    )


def sources():
    p = Path(__file__)
    return {**lane.sources(), p.name: sha256(p.read_bytes()).hexdigest()}


def run(reverse, screen):
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with (
        patch.object(live, "slots", adapter),
        patch.object(live, "capture", lane.capture),
        patch.object(lane, "build", build),
    ):
        if screen:
            return turns.study.compare.run(screen, reverse)
        return live.run(reverse, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--screen", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
