"""D512 fixed 4/6 packing using native BF16 pairs for exact residuals.

Lanes i and i+16 each load 8 BF16s of the same K16, write four bytes, and
share a scale written by i. No shared scratch. The consumer still waits for
all pack CTAs before its first TMA load. The four losses per lane accumulate
in the same FP32 order as the compact packer.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from . import probe_projection_compact as compact

probe = compact.probe


@dataclass(frozen=True)
class Native(compact.bits.Bits):
    packed_error: bool = True
    pair_mul: bool = False

    @cute.jit
    def _local_candidate(self, values, factor):
        inv = nvvm.inline_ptx_hl(
            "{.reg .f32 r,d,nr; rcp.approx.ftz.f32 r, {$r0}; "
            "neg.f32 nr,r; fma.rn.f32 d, nr, {$r0}, 0f3F800000; fma.rn.f32 {$w0},d,r,r;}",
            write_only_types=[Float32],
            read_only_args=[factor],
        )
        loss, word = Float32(0), Int32(0)
        for j in cutlass.range_constexpr(4):
            a, b = values[2 * j], values[2 * j + 1]
            if cutlass.const_expr(self.pair_mul):
                l, r = nvvm.inline_ptx_hl(
                    "{.reg .b64 v,d,z; mov.b64 v, {{$r0}, {$r1}}; mov.b64 d, {{$r2}, {$r2}}; "
                    "mul.rn.f32x2 z,v,d; mov.b64 {{$w0}, {$w1}},z;}",
                    write_only_types=[Float32, Float32],
                    read_only_args=[a, b, inv],
                )
            else:
                l, r = a * inv, b * inv
            pair = Int32(self._quantize_pair(l, r))
            word |= (pair & 255) << (8 * j)
            packed = nvvm.inline_ptx_hl(
                "{.reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, {$r0}; cvt.rn.bf16x2.e2m1x2 {$w0},a;}",
                write_only_types=[Uint32],
                read_only_args=[pair],
            )
            if cutlass.const_expr(self.packed_error):
                # q*s is exact in BF16. Every nonzero reconstruction is
                # within a factor of two of the input unless both fits
                # saturate to the same scale. See the study for the proof.
                error = nvvm.inline_ptx_hl(
                    "{.reg .b32 v,s; prmt.b32 v, {$r0}, {$r1}, 0x7632; "
                    "prmt.b32 s, {$r2}, {$r2}, 0x3232; fma.rn.bf16x2 {$w0}, {$r3}, s, v;}",
                    write_only_types=[Uint32],
                    read_only_args=[a, b, -factor, packed],
                )
                da = (error << 16).bitcast(Float32)
                db = (error & Uint32(0xFFFF0000)).bitcast(Float32)
            else:
                u = (packed << 16).bitcast(Float32)
                v = (packed & Uint32(0xFFFF0000)).bitcast(Float32)
                da, db = nvvm.inline_ptx_hl(
                    "fma.rn.f32 {$w0}, {$r0}, {$r2}, {$r3}; "
                    "fma.rn.f32 {$w1}, {$r1}, {$r2}, {$r4};",
                    write_only_types=[Float32, Float32],
                    read_only_args=[u, v, -factor, a, b],
                )
            loss += da * da + db * db
        return loss, word


def pack(warps, style):
    if style == "clamp":
        return compact.pack(warps, style)
    if style not in ("expand", "error", "expand2", "error2"):
        raise ValueError(style)
    return Native(
        512, True, warps, True, 2, style.startswith("error"), style.endswith("2")
    )


def build(x, w, spec, copies):
    if len(spec) == 8:
        return probe.default_build(x, w, spec, copies)
    stripe, style, warps = spec
    return probe.build(x, w, pack(warps, style), compact.product(stripe, 2), copies)


def plans():
    for stripe in (2, 1):
        for style in ("clamp", "expand", "error", "expand2", "error2"):
            for w in (4, 6, 8, 12, 16):
                yield stripe, style, w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cases = list(plans())
    if args.smoke:
        cases = [c for c in cases if c[0] == 2 and c[-1] == 6]
    with torch.cuda.stream(torch.cuda.Stream()):
        data = probe.screen(cases, 8, build)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
