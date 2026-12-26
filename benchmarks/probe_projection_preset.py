"""Select exact D512 scale multipliers instead of dividing by a dynamic outer.

The joint packer only ever uses 1/128 or 1/1024. Scaling the rounded FP32
constants 1/6 and 1/4 by the inverse power of two changes only the exponent.
All quantization, residuals, tie decisions and writes match NativePack.
"""

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_fold as fold
from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (4, 7168, 0)


@dataclass(frozen=True)
class Preset(fold.Fold):
    # Keep the production encoder unchanged while testing dynamic operands.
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
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[src.iterator + off],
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
        six, four = Float32(128 / 6), Float32(128 / 4)
        if outer == Float32(1 / 1024):
            six, four = Float32(1024 / 6), Float32(1024 / 4)
        codes = nvvm.inline_ptx_hl(
            "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[Int16],
            read_only_args=[
                peak * six,
                peak * four,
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


def plans():
    yield BASE
    for warps in (4, 8, 12):
        for jobs in (7168, 6144, 4608, 9216):
            if jobs % warps:
                continue
            for mode in (1,) if jobs == 9216 else (1, 2):
                yield warps, jobs, mode


def pack(spec):
    return FrontPack(512, True) if tuple(spec) == BASE else Preset(512, True, *spec)


def build(spec):
    return pack(spec), lane.gemm(2)


def sources():
    return {
        **fold.sources(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, turns.__file__))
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
        result = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
