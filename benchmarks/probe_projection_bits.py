"""D512 dynamic 4/6 pack. Keep the GEMM and both saved sources unchanged."""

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
class Bits(HandoffPack):
    pack_warps: int = 8
    paired: bool = False
    arithmetic: int = 1
    trigger = True
    reference = HandoffPack.encode46
    candidate = HandoffPack._local_candidate

    def __post_init__(self):
        super().__post_init__()
        if self.pack_warps not in (2, 4, 6, 8, 12, 16) or self.arithmetic not in (
            0,
            1,
            2,
        ):
            raise ValueError("Invalid D512 pack schedule")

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
        if cutlass.const_expr(self.paired):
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
            e6, word = self._candidate(
                values, (bias + (c6 << 20)).bitcast(Float32), False
            )
            e4, alt = self._candidate(
                values, (bias + (c4 << 20)).bitcast(Float32), False
            )
            scale = c6
            if e4 < e6:
                scale, word = c4, alt
        else:
            word, scale = self.reference(values, outer, False)
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (off >> 1), word],
        )
        if lane < 16:
            s[((warp >> 6) << 10) | ((warp & 1) << 9) | ((warp & 62) << 3) | lane] = (
                Uint8(scale)
            )

    @cute.jit
    def _local_candidate(self, values, factor):
        if cutlass.const_expr(self.arithmetic == 0):
            loss, word = self.candidate(values, factor)
        else:
            # Factor lies in [2^-16, 3.5]. No input or result of this
            # reciprocal can be subnormal. Keep both refinement FMAs.
            inv = nvvm.inline_ptx_hl(
                "{.reg .f32 r,d,nr; rcp.approx.ftz.f32 r, {$r0}; "
                "neg.f32 nr,r; fma.rn.f32 d, nr, {$r0}, 0f3F800000; fma.rn.f32 {$w0},d,r,r;}",
                write_only_types=[Float32],
                read_only_args=[factor],
            )
            loss = Float32(0)
            word = Int32(0)
            for j in cutlass.range_constexpr(4):
                a, b = values[2 * j], values[2 * j + 1]
                pair = Int32(self._quantize_pair(a * inv, b * inv))
                word |= (pair & 255) << (j * 8)
                u, v = self._decode_native_pair(pair)
                if cutlass.const_expr(self.arithmetic == 2):
                    # E2M1 x E4M3 x power of two is exact in FP32.
                    da, db = nvvm.inline_ptx_hl(
                        "fma.rn.f32 {$w0}, {$r0}, {$r2}, {$r3}; "
                        "fma.rn.f32 {$w1}, {$r1}, {$r2}, {$r4};",
                        write_only_types=[Float32, Float32],
                        read_only_args=[u, v, -factor, a, b],
                    )
                else:
                    da, db = a - u * factor, b - v * factor
                loss += da * da + db * db
        return loss, word


def build(x, w, spec, copies):
    if len(spec) == 8:
        return probe.default_build(x, w, spec, copies)
    stripe, warps, paired, arithmetic = spec
    pack = Bits(512, True, warps, bool(paired), arithmetic)
    return probe.build(
        x, w, pack, probe.compile_variant(4, 2, 2, 64, 64, 2, stripe, 1), copies
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--stripe", type=int, choices=(1, 2), required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    plans = [
        (args.stripe, w, p, a) for w in (4, 8, 16) for p in (0, 1) for a in (0, 1, 2)
    ]
    if args.smoke:
        plans = [(args.stripe, 8, i, 2) for i in (0, 1)]
    with torch.cuda.stream(torch.cuda.Stream()):
        out = probe.screen(plans, 8, build)
    with args.out.open("x") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    main()
