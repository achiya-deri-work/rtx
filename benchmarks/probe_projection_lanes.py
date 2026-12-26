"""Compare scale encoding, BF16 peak reduction and lane maps on D512 O."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import median

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.eden_projection import HandoffPack

from .probe_projection_handoff import build, gemm
from .probe_projection_turn import compile_turn


@dataclass(frozen=True)
class Lanes(HandoffPack):
    pack_warps: int = 8
    rows: int = 4
    peak_pairs: bool = False
    paired_scale: bool = False

    @cute.jit
    def pack(self, src, q, s, warp, outer):
        lane = cute.arch.lane_idx()
        tile = warp // 64
        if cutlass.const_expr(self.rows == 4):
            row = tile // 4 * 128 + warp // 2 % 32 + lane % 16 // 4 * 32
            col = tile % 4 * 128 + warp % 2 * 64 + lane % 4 * 16 + lane // 16 * 8
            sf = tile * 1024 + warp % 2 * 512 + warp // 2 % 32 * 16 + lane
        else:
            row = warp // 2 + lane % 16 // (16 // self.rows)
            if cutlass.const_expr(self.rows == 2):
                row = warp // 4 * 2 + lane % 16 // 8
                col = warp % 4 * 128 + lane % 8 * 16 + lane // 16 * 8
            else:
                col = warp % 2 * 256 + lane % 16 * 16 + lane // 16 * 8
            sf = self.scale_offset(row * 512 + col, 512)
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[src.iterator + row * 512 + col],
        )
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = (words[j] << 16).bitcast(Float32)
            values[2 * j + 1] = (words[j] & Uint32(0xFFFF0000)).bitcast(Float32)
        if cutlass.const_expr(self.peak_pairs):
            hi = nvvm.inline_ptx_hl(
                "{.reg .b32 a,b,c,d; and.b32 a, {$r0}, 0x7fff7fff; and.b32 b, {$r1}, 0x7fff7fff; "
                "and.b32 c, {$r2}, 0x7fff7fff; and.b32 d, {$r3}, 0x7fff7fff; "
                "max.NaN.bf16x2 a,a,b; max.NaN.bf16x2 c,c,d; max.NaN.bf16x2 {$w0},a,c;}",
                write_only_types=[Uint32],
                read_only_args=list(words),
            )
            top = cutlass.max(hi << 16, hi & Uint32(0xFFFF0000))
            peak = cutlass.max(top, cute.arch.shuffle_sync_bfly(top, 16)).bitcast(
                Float32
            )
        else:
            peak = self._peak(values, False)
        a = peak * (Float32(1 / 6) / outer)
        b = peak * (Float32(1 / 4) / outer)
        if cutlass.const_expr(self.paired_scale):
            codes = nvvm.inline_ptx_hl(
                "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[Int16],
                read_only_args=[a, b],
            )
            c6 = Uint8(cutlass.max(Int32(codes) & 255, Int32(8)))
            c4 = Uint8(cutlass.max((Int32(codes) >> 8) & 255, Int32(8)))
        else:
            c6 = self._e4m3_scale(a).bitcast(Uint8)
            c4 = self._e4m3_scale(b).bitcast(Uint8)
        off = outer.bitcast(Int32) - Int32(7 << 23)
        e6, word = self._candidate(
            values, (off + (Int32(c6) << 20)).bitcast(Float32), False
        )
        e4, alt = self._candidate(
            values, (off + (Int32(c4) << 20)).bitcast(Float32), False
        )
        scale = c6
        if e4 < e6:
            word, scale = alt, c4
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (row * 512 + col) // 2, word],
        )
        if lane < 16:
            s[sf] = scale


def variants():
    for rows in (4, 1, 2):
        for w in (4, 8, 16):
            for peak in (False, True):
                for pair in (False, True):
                    yield (
                        f"{rows}_{w}_{int(peak)}_{int(pair)}",
                        Lanes(512, True, w, rows, peak, pair),
                    )


@torch.inference_mode()
def sweep(stages):
    torch.manual_seed(711)
    x = torch.randn(4096, 512, device="cuda").bfloat16()
    w = torch.randn(512, 512, device="cuda").mul_(0.02).bfloat16()
    fn = compile_turn(stages, False, True, 4, 3)
    base = HandoffPack(512, True)
    graphs = {
        "old": build(x, w, base, gemm(4, True), 8),
        "unroll": build(x, w, base, fn, 8),
    }
    for key, op in variants():
        print(key, flush=True)
        graphs[key] = build(x, w, op, fn, 8)
    for scale in (0.0, 1e-5, 1.0, 5.0, 1.0):
        x.normal_(std=scale)
        w.normal_(std=0.02)
        for name, (g, out) in graphs.items():
            for t in out:
                t.view(torch.uint8).fill_(13 if name == "old" else 145)
            g.replay()
            for j, (val, ref) in enumerate(zip(out, graphs["old"][1], strict=True)):
                assert torch.equal(val.view(torch.uint8), ref.view(torch.uint8)), (
                    name,
                    scale,
                    j,
                )
    times = {k: [] for k in graphs}
    rng = Random(743)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for j in range(26):
        for key in rng.sample(list(graphs), len(graphs)):
            g = graphs[key][0]
            g.replay()
            a.record()
            for _ in range(16):
                g.replay()
            b.record()
            b.synchronize()
            if j >= 4:
                times[key].append(a.elapsed_time(b) * 1000 / 128)
    print(
        "old",
        median(times["old"]),
        "unroll",
        median(times["unroll"]),
        sorted((round(median(v), 3), k) for k, v in times.items())[:6],
        flush=True,
    )
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "stages": stages,
        "us": times,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--stages", type=int, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        a.out.write_text(json.dumps(sweep(a.stages), indent=2, allow_nan=False))
