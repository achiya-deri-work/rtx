"""Pair the 7168-warp native encoder with permuted W reads and direct stores.

The 4/6 fits and K order are unchanged. Each thread writes its own contiguous
BF16 output vector without sharing registers across lanes via shared memory.
"""

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_vector import permute, set_vector
from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_turns as turns
from .probe_projection_burst import Burst

lane, live = turns.lane, turns.live
BASE = (0, 0, 2, 2, 2)


@dataclass(frozen=True)
class Mapped(FrontPack):
    vec: int

    @cute.jit
    def pack(self, src, q, s, warp, outer):
        lane = cute.arch.lane_idx()
        # A warp produces four rows x 64. Lanes i and i+16 share a scale.
        row = ((warp >> 8) << 7) | ((warp >> 1) & 31) | ((lane & 12) << 3)
        col = (
            ((warp & 192) << 1)
            | ((warp & 1) << 6)
            | ((lane & 3) << 4)
            | ((lane & 16) >> 1)
        )
        off = (row << 9) | col
        source = off
        if outer == Float32(1 / 1024):
            source = (permute(row, self.vec) << 9) | col
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[src.iterator + source],
        )
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = (words[j] << 16).bitcast(Float32)
            values[2 * j + 1] = (words[j] & Uint32(0xFFFF0000)).bitcast(Float32)
        # Max on BF16 magnitudes before expanding the exponent for /4, /6.
        h = nvvm.inline_ptx_hl(
            "{.reg .b32 a,b,c,d; and.b32 a, {$r0}, 0x7fff7fff; and.b32 b, {$r1}, 0x7fff7fff; "
            "and.b32 c, {$r2}, 0x7fff7fff; and.b32 d, {$r3}, 0x7fff7fff; "
            "max.NaN.bf16x2 a,a,b; max.NaN.bf16x2 c,c,d; max.NaN.bf16x2 {$w0},a,c;}",
            write_only_types=[Uint32],
            read_only_args=list(words),
        )
        h = cutlass.max(h << 16, h & Uint32(0xFFFF0000))
        peak = cutlass.max(h, cute.arch.shuffle_sync_bfly(h, 16)).bitcast(Float32)
        codes = nvvm.inline_ptx_hl(
            "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[Int16],
            read_only_args=[
                peak * (Float32(1 / 6) / outer),
                peak * (Float32(1 / 4) / outer),
            ],
        )
        c6 = cutlass.max(Int32(codes) & 255, Int32(8))
        c4 = cutlass.max((Int32(codes) >> 8) & 255, Int32(8))
        bias = outer.bitcast(Int32) - Int32(7 << 23)
        e6, word = self._candidate(values, (bias + (c6 << 20)).bitcast(Float32), False)
        e4, alt = self._candidate(values, (bias + (c4 << 20)).bitcast(Float32), False)
        scale = c6
        if e4 < e6:
            scale, word = c4, alt
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (off >> 1), word],
        )
        if lane < 16:
            s[((warp >> 6) << 10) | ((warp & 1) << 9) | ((warp & 62) << 3) | lane] = (
                Uint8(scale)
            )


class Vectors(Burst):
    glu_scratch_elems = 4

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        for j in cutlass.range_constexpr(64 // self.vec):
            pos = j % 4 * 2 + j // 4 * 4 * self.vec
            row = tile[0] * 128 + coords[pos][0]
            col = tile[1] * 128 + permute(coords[pos][1], self.vec)
            words = cute.make_rmem_tensor(self.vec // 2, Uint32)
            for i in cutlass.range_constexpr(self.vec // 2):
                p = pos + i * 8
                words[i] = self.convert(acc[p], acc[p + 1])
            nvvm.inline_ptx_hl(
                self.store,
                read_only_args=[out.iterator + row * self.n + col]
                + [words[i] for i in range(self.vec // 2)],
            )


def plans():
    yield BASE
    yield from product((4, 8, 16), (0, 1), (2, 3), (2, 1), (2,))


def build(spec):
    if spec == BASE:
        return FrontPack(512, True), lane.gemm(2)
    vec, post, stages, loaders, stripe = spec
    cls = type("Vector_" + "_".join(map(str, spec)), (Vectors,), {"post": bool(post)})
    set_vector(cls, vec)
    fn = lane.probe.compile_variant(
        4, 2, stages, 64, 64, 2, stripe, 1, kernel=cls, loader_warps=loaders
    )
    return Mapped(512, True, vec), fn


def sources():
    return {
        **lane.sources(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    "benchmarks/probe_projection_burst.py",
                    "rtx/kernels/projection_vector.py",
                ),
            )
        },
    }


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
