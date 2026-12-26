"""D512 projection with two simultaneous 4/6 fits, without changing rounding.

For job u and lane l, native warp = u//2, native lane = (l&23)|8*(u%2).
Bit 4 owns the high 8 BF16 values of a K16, bit 3 selects /4 vs /6.
The two fits share a register shuffle, never shared memory. Only bit-3
clear lanes store the winning payload. Only lanes 0..7 store scale bytes.
The consumer waits for both X and W with the usual PDL wait.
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

from rtx.kernels.projection_warp import FrontPack, NativePack

from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (4, 7168, 0)


@dataclass(frozen=True)
class Concurrent(NativePack):
    warps: int
    jobs: int
    broadcast: bool

    @cute.jit
    def pack(self, src, q, s, u, outer):
        tid = cute.arch.lane_idx()
        warp = u >> 1
        idx = (tid & 23) | ((u & 1) << 3)
        row = ((warp >> 8) << 7) | ((warp >> 1) & 31) | ((idx & 12) << 3)
        col = (
            ((warp & 192) << 1)
            | ((warp & 1) << 6)
            | ((tid & 3) << 4)
            | ((tid & 16) >> 1)
        )
        off = (row << 9) | col
        if cutlass.const_expr(self.broadcast):
            # Half the lanes fetch the panel. All lanes participate in the shuffle.
            words = cute.make_rmem_tensor(4, Uint32)
            words.fill(Uint32(0))
            if (tid & 8) == 0:
                vals = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[src.iterator + off],
                )
                for j in cutlass.range_constexpr(4):
                    words[j] = vals[j]
            for j in cutlass.range_constexpr(4):
                words[j] = cute.arch.shuffle_sync(words[j], tid & 23)
        else:
            words = nvvm.inline_ptx_hl(
                "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Uint32] * 4,
                read_only_args=[src.iterator + off],
            )
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = (words[j] << 16).bitcast(Float32)
            values[2 * j + 1] = (words[j] & Uint32(0xFFFF0000)).bitcast(Float32)
        h = nvvm.inline_ptx_hl(
            "{.reg .b32 a,b,c,d; and.b32 a, {$r0}, 0x7fff7fff; and.b32 b, {$r1}, 0x7fff7fff; "
            "and.b32 c, {$r2}, 0x7fff7fff; and.b32 d, {$r3}, 0x7fff7fff; "
            "max.NaN.bf16x2 a,a,b; max.NaN.bf16x2 c,c,d; max.NaN.bf16x2 {$w0},a,c;}",
            write_only_types=[Uint32],
            read_only_args=[words[0], words[1], words[2], words[3]],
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
        code = cutlass.max((Int32(codes) >> (tid & 8)) & 255, Int32(8))
        bias = outer.bitcast(Int32) - Int32(7 << 23)
        loss, word = self._candidate(
            values, (bias + (code << 20)).bitcast(Float32), False
        )
        alt = cute.arch.shuffle_sync_bfly(word, 8)
        e4 = cute.arch.shuffle_sync_bfly(loss, 8)
        if e4 < loss:
            word = alt
            code = cutlass.max((Int32(codes) >> 8) & 255, Int32(8))
        if (tid & 8) == 0:
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[q.iterator + (off >> 1), word],
            )
        if tid < 8:
            s[((warp >> 6) << 10) | ((warp & 1) << 9) | ((warp & 62) << 3) | idx] = (
                Uint8(code)
            )

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args).launch(
            grid=(self.jobs // self.warps, 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args):
        w, f, qx, sx, qw, sw = args
        nvvm.griddepcontrol("launch_dependents")
        u = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (u == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        if u < 2048:
            self.pack(w, qw, sw, u, fw)
        else:
            self.pack(x, qx, sx, u - 2048, fx)
        if cutlass.const_expr(self.jobs < 18432):  # noqa: SIM102
            if u < 18432 - self.jobs:
                self.pack(x, qx, sx, u + self.jobs - 2048, fx)


def plans():
    yield BASE
    for jobs in (18432, 14336, 9216):
        for broadcast in (0, 1):
            for warps in (4, 8, 12, 16):
                if jobs % warps == 0:
                    yield warps, jobs, broadcast


def build(spec):
    warps, jobs, mode = spec
    op = (
        FrontPack(512, True)
        if tuple(spec) == BASE
        else Concurrent(512, True, warps, jobs, bool(mode))
    )
    return op, lane.gemm(2)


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
        result = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
