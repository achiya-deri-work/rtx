"""D512 packer with explicit lane pairing, word reuse and a checked RCP fast path."""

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

from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (4, 7168, 16, 0)


@cute.kernel
def reciprocal_kernel(x, y, z):
    i = cute.arch.thread_idx()[0]
    y[i] = nvvm.inline_ptx_hl(
        "rcp.approx.ftz.f32 {$w0}, {$r0};",
        write_only_types=[Float32],
        read_only_args=[x[i]],
    )
    z[i] = nvvm.inline_ptx_hl(
        "{.reg .f32 r,d,nr; rcp.approx.ftz.f32 r, {$r0}; "
        "neg.f32 nr,r; fma.rn.f32 d, nr, {$r0}, 0f3F800000; fma.rn.f32 {$w0},d,r,r;}",
        write_only_types=[Float32],
        read_only_args=[x[i]],
    )


@cute.jit
def probe(x, y, z):
    reciprocal_kernel(x, y, z).launch(grid=(1, 1, 1), block=(238, 1, 1))


def check_domain():
    # This is a device test. PTX does not guarantee exact rounding for rcp.approx.
    scales = (
        torch.arange(8, 127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().cuda()
    )
    x = torch.cat([scales / 1024, scales / 128])
    y, z = torch.empty_like(x), torch.empty_like(x)
    probe(*(cute.runtime.from_dlpack(t) for t in (x, y, z)))
    if not (torch.equal(y, z) and torch.equal(z, x.double().reciprocal().float())):
        raise RuntimeError("Hardware reciprocal differs on the 238 D512 scale cases")
    return y.view(torch.int32).tolist()


@dataclass(frozen=True)
class PairPack(turns.TurnPack):
    partner: int
    mode: int

    @cute.jit
    def pack(self, src, q, s, warp, outer):
        tid = cute.arch.lane_idx()
        # Move the partner bit into bit 4 of the logical lane.
        low = self.partner - 1
        lane = (
            (tid & low)
            | ((tid >> 1) & (15 - low))
            | ((tid & self.partner) * (16 // self.partner))
        )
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
        # Max on BF16 magnitudes before expanding the exponent for /4, /6.
        h = nvvm.inline_ptx_hl(
            "{.reg .b32 a,b,c,d; and.b32 a, {$r0}, 0x7fff7fff; and.b32 b, {$r1}, 0x7fff7fff; "
            "and.b32 c, {$r2}, 0x7fff7fff; and.b32 d, {$r3}, 0x7fff7fff; "
            "max.NaN.bf16x2 a,a,b; max.NaN.bf16x2 c,c,d; max.NaN.bf16x2 {$w0},a,c;}",
            write_only_types=[Uint32],
            read_only_args=list(words),
        )
        h = cutlass.max(h << 16, h & Uint32(0xFFFF0000))
        peak = cutlass.max(h, cute.arch.shuffle_sync_bfly(h, self.partner)).bitcast(
            Float32
        )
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
        e6, word = self.fit(words, (bias + (c6 << 20)).bitcast(Float32))
        e4, alt = self.fit(words, (bias + (c4 << 20)).bitcast(Float32))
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

    @cute.jit
    def fit(self, words, factor):
        if cutlass.const_expr(self.mode & 1):
            inv = nvvm.inline_ptx_hl(
                "rcp.approx.ftz.f32 {$w0}, {$r0};",
                write_only_types=[Float32],
                read_only_args=[factor],
            )
        else:
            inv = nvvm.inline_ptx_hl(
                "{.reg .f32 r,d,nr; rcp.approx.ftz.f32 r, {$r0}; "
                "neg.f32 nr,r; fma.rn.f32 d, nr, {$r0}, 0f3F800000; fma.rn.f32 {$w0},d,r,r;}",
                write_only_types=[Float32],
                read_only_args=[factor],
            )
        loss = Float32(0)
        codes = cute.make_rmem_tensor(4, Int32)
        for i in cutlass.range_constexpr(4):
            a = (words[i] << 16).bitcast(Float32)
            b = (words[i] & Uint32(0xFFFF0000)).bitcast(Float32)
            codes[i] = Int32(self._quantize_pair(a * inv, b * inv))
            # Keep the original BF16 pair available for both residuals.
            residual = nvvm.inline_ptx_hl(
                "{.reg .b8 a,b,c,d; .reg .b32 v,s; mov.b32 {a,b,c,d}, {$r0}; "
                "cvt.rn.bf16x2.e2m1x2 v,a; prmt.b32 s, {$r1}, {$r1}, 0x3232; "
                "fma.rn.bf16x2 {$w0},v,s,{$r2};}",
                write_only_types=[Uint32],
                read_only_args=[codes[i], -factor, words[i]],
            )
            da = (residual << 16).bitcast(Float32)
            db = (residual & Uint32(0xFFFF0000)).bitcast(Float32)
            loss += da * da + db * db
        if cutlass.const_expr(self.mode & 2):
            word = nvvm.inline_ptx_hl(
                "{.reg .b32 lo,hi; prmt.b32 lo, {$r0}, {$r1}, 0x4040; "
                "prmt.b32 hi, {$r2}, {$r3}, 0x4040; prmt.b32 {$w0}, lo, hi, 0x5410;}",
                write_only_types=[Int32],
                read_only_args=[codes[0], codes[1], codes[2], codes[3]],
            )
        else:
            word = Int32(0)
            for i in cutlass.range_constexpr(4):
                word |= (codes[i] & 255) << (i * 8)
        return loss + cute.arch.shuffle_sync_bfly(loss, self.partner), word


def plans():
    yield BASE
    for warps, jobs in ((4, 7168), (4, 6144), (8, 7168)):
        for partner in (1, 4, 16):
            for mode in (0, 1, 2, 3):
                spec = (warps, jobs, partner, mode)
                if spec != BASE:
                    yield spec


def pack(spec):
    if tuple(spec) == BASE:
        return FrontPack(512, True)
    warps, jobs, partner, mode = spec
    return PairPack(512, True, warps, jobs, 0, partner, mode)


def build(spec):
    return pack(spec), lane.gemm(2)


def sources():
    return {
        **lane.sources(),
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
    bits = check_domain()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.reverse, a.screen)
        result["inverse_bits"] = bits
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
