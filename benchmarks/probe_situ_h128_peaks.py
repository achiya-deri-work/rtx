"""Screen exact H128 peak scans inside both compiled expert passes."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import _peaks
from rtx.kernels.situ_eden_peaks import Peaks, _warp_max

from .compare_situ_mx import capture, inputs, oracle, screen
from .compare_situ_step import dynamic, schedules


@dataclass(frozen=True)
class Wide(Peaks):
    rounds: int = 4

    @property
    def gate_chunks(self):
        return 2 * self.h * self.experts * self.k // (512 * self.rounds)

    @property
    def weight_chunks(self):
        return self.gate_chunks + self.o * self.h // (512 * self.rounds)

    @cute.jit
    def peak(self, src, row, width: cutlass.Constexpr):
        # Benchmark only. D < 2048, inherited compact path uses 2048
        # to designate weight chunks, whose actual size varies here.
        result = Float32(0)
        if cutlass.const_expr(width == 2048):
            lane = cute.arch.lane_idx()
            val = Uint32(0)
            for i in cutlass.range_constexpr(self.rounds):
                start = row * self.rounds * 512 + i * 512 + lane * 16
                words = nvvm.inline_ptx_hl(
                    "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                    write_only_types=[Uint32] * 8,
                    read_only_args=[src.iterator + start],
                )
                for j in cutlass.range_constexpr(8):
                    if cutlass.const_expr(i == 0 and j == 0):
                        val = words[j] & Uint32(0x7FFF7FFF)
                    else:
                        val = nvvm.inline_ptx_hl(
                            "max.u16x2 {$w0}, {$r0}, {$r1};",
                            write_only_types=[Uint32],
                            read_only_args=[val, words[j] & Uint32(0x7FFF7FFF)],
                        )
            result = _warp_max(
                cutlass.max(Int32(val) & 0xFFFF, Int32(val) >> 16) << 16
            ).bitcast(Float32)
        else:
            result = self.xpeak(src, row, width)
        return result

    xpeak = Peaks.peak


def run(idx):
    shape, plans = schedules(idx, wide=True)
    plan = replace(plans["nv"], grouped_scales=True)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    x, g, w = [a.detach() for a in args[:3]]
    assert x.shape[1] < 2048 and g.data_ptr() % 32 == w.data_ptr() % 32 == 0
    assert g.numel() == 2 * w.numel() and w.numel() % 16384 == 0
    check = (x, g.flatten(0, 1), w.flatten(0, 1), 0.5, True, shape[0], False)
    expected = _peaks(*check)

    def fn(x, gu, w, v):
        return dynamic("nv", plan, x, gu, w, (ids, v, inv))

    graphs = {}
    info = {}
    for n in (0, 1, 2, 4, 8):

        def maker(*a, n=n):
            return Wide(*a, rounds=n) if n else Peaks(*a)

        with patch("rtx.kernels.situ_eden_peaks.Peaks", maker):
            for u, v in zip(_peaks(*check), expected, strict=True):
                torch.testing.assert_close(u, v, rtol=0, atol=0)
            graphs[n] = capture(fn, args, dy)
        info[n] = screen(graphs[n], ref)[0]
        print(idx, n, info[n], flush=True)
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip(args[:3], (1, 0.02, 0.02), strict=True):
                t.normal_(std=std)
            dy.normal_(std=0.01)
        for n, (f, b, y, grads) in graphs.items():
            torch.manual_seed(seed)
            f.replay()
            b.replay()
            if n == 0:
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                for u, v in zip(
                    (y, *grads), (graphs[0][2], *graphs[0][3]), strict=True
                ):
                    torch.testing.assert_close(u, v, rtol=0, atol=0)
    return {"shape": shape, "ms": info}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            torch.compiler.reset()
            results.append(run(i))
            a.out.write_text(json.dumps(results, indent=2) + "\n")
