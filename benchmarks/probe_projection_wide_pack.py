"""D512 fixed 4/6 packing with an entire K16 group per lane."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.eden_projection import HandoffPack

from . import probe_projection_warps as probe


@dataclass(frozen=True)
class Wide(HandoffPack):
    pack_warps: int
    raster: int = 1
    load: int = 8

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args, m).launch(
            grid=((m + n) // self.pack_warps, 1, 1),
            block=(self.pack_warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        w, f, qx, sx, qw, sw = args
        nvvm.griddepcontrol("launch_dependents")
        warp = cute.arch.block_idx()[0] * self.pack_warps + cute.arch.warp_idx()
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (warp == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        if warp < m:
            self.pack(x, qx, sx, warp, fx)
        else:
            self.pack(w, qw, sw, warp - m, fw)

    @cute.jit
    def pack(self, src, q, s, warp, outer):
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.raster == 1):
            at = warp * 512 + lane * 16
        else:
            tile = warp // 32
            row = tile // 4 * 128 + warp % 32 + lane % 16 // 4 * 32
            col = tile % 4 * 128 + lane // 16 * 64 + lane % 4 * 16
            at = row * 512 + col
        if cutlass.const_expr(self.load == 8):
            words = nvvm.inline_ptx_hl(
                "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                write_only_types=[Uint32] * 8,
                read_only_args=[src.iterator + at],
            )
        else:
            words = cute.make_rmem_tensor(8, Uint32)
            for half in cutlass.range_constexpr(2):
                tmp = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[src.iterator + at + half * 8],
                )
                for j in cutlass.range_constexpr(4):
                    words[half * 4 + j] = tmp[j]
        lo, hi = cute.make_rmem_tensor(8, Float32), cute.make_rmem_tensor(8, Float32)
        peak = Uint32(0)
        for j in cutlass.range_constexpr(4):
            lo[2 * j] = (words[j] << 16).bitcast(Float32)
            lo[2 * j + 1] = (words[j] & Uint32(0xFFFF0000)).bitcast(Float32)
            hi[2 * j] = (words[j + 4] << 16).bitcast(Float32)
            hi[2 * j + 1] = (words[j + 4] & Uint32(0xFFFF0000)).bitcast(Float32)
            peak = nvvm.inline_ptx_hl(
                "{.reg .b32 a,b,c; mov.b32 c, {$r2}; and.b32 a, {$r0}, 0x7fff7fff; and.b32 b, {$r1}, 0x7fff7fff; "
                "max.NaN.bf16x2 a,a,b; max.NaN.bf16x2 {$w0},a,c;}",
                write_only_types=[Uint32],
                read_only_args=[words[j], words[j + 4], peak],
            )
        maximum = cutlass.max(peak << 16, peak & Uint32(0xFFFF0000)).bitcast(Float32)
        codes = nvvm.inline_ptx_hl(
            "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[Int16],
            read_only_args=[
                maximum * (Float32(1 / 6) / outer),
                maximum * (Float32(1 / 4) / outer),
            ],
        )
        c6 = Uint8(cutlass.max(Int32(codes) & 255, Int32(8)))
        c4 = Uint8(cutlass.max((Int32(codes) >> 8) & 255, Int32(8)))
        off = outer.bitcast(Int32) - Int32(7 << 23)
        f6 = (off + (Int32(c6) << 20)).bitcast(Float32)
        f4 = (off + (Int32(c4) << 20)).bitcast(Float32)
        l6, a = self._local_candidate(lo, f6)
        h6, b = self._local_candidate(hi, f6)
        l4, c = self._local_candidate(lo, f4)
        h4, d = self._local_candidate(hi, f4)
        code = c6
        if l4 + h4 < l6 + h6:
            code, a, b = c4, c, d
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + at // 2, a, b],
        )
        s[self.scale_offset(at, 512)] = code


def run(copies):
    graphs = {}

    def build(x, w, spec, count):
        op = HandoffPack(512, True)
        if len(spec) > 8:
            op = Wide(512, True, *spec[8:])
        stripe = spec[6]
        if stripe not in graphs:
            graphs[stripe] = probe.compile_variant(*spec[:8])
        return probe.build(x, w, op, graphs[stripe], count)

    schedules = (
        (4, 2, 2, 64, 64, 2, 1, 1, warps, raster, load)
        for warps in (2, 4, 8, 16)
        for raster in (1, 4)
        for load in (8, 4)
    )
    return probe.screen(schedules, copies, build)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()), a.out.open("x") as f:
        json.dump(run(8), f, indent=2, allow_nan=False)
