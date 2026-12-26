"""Measure a 256-bit H128 weight-only peak scan against current NVFP4 refresh."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _square_weights
from rtx.experimental_situ_step import _pack, _schedule
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import _block_max, _warp_max

from .compare_situ_mx import inputs, measure, oracle, speed
from .compare_situ_step import WithRefresh, prepare, schedules


@dataclass(frozen=True)
class WeightScan:
    """Each warp visits 512 BF16 elements per vector round, in reverse warp order.

    Absolute BF16 magnitudes sort as unsigned integers, NaNs above infinity.
    Merge the even and odd maxima after processing both halves in parallel.
    The reduction grid consumes complete groups of four partials per bank.
    """

    vecs: int

    @cute.jit
    def __call__(self, g, args, n: Int32, d: Int32, stream):
        w, partial, outer = args
        self.scan(g, w, partial, n).launch(
            grid=(3 * n // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(partial, outer, n).launch(
            grid=(2, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.jit
    def peak(self, src, row):
        lane = cute.arch.lane_idx()
        val = Uint32(0)
        for i in cutlass.range_constexpr(self.vecs):
            start = row * self.vecs * 512 + i * 512 + lane * 16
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
        return _warp_max(cutlass.max(Int32(val) & 0xFFFF, Int32(val) >> 16) << 16)

    @cute.kernel
    def scan(self, g, w, partial, n: Int32):
        pos = 3 * n - 1 - (cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx())
        peak = Int32(0)
        if pos < 2 * n:
            peak = self.peak(g, pos)
        else:
            peak = self.peak(w, pos - 2 * n)
        if cute.arch.lane_idx() == 0:
            partial[pos] = peak.bitcast(Float32)

    @cute.kernel
    def finish(self, partial, outer, n: Int32):
        idx = cute.arch.block_idx()[0]
        bits = _block_max(partial, 2 * idx * n, (2 + idx) * n)
        if cute.arch.thread_idx()[0] == 0:
            peak = cute.arch.fmax(bits.bitcast(Float32), Float32(1e-20), nan=True)
            outer[idx] = peak * Float32(1 / 1536)


def weight_scan(g, w, vecs):
    n = w.numel() // (512 * vecs)
    assert n % 4 == 0 and w.numel() == n * 512 * vecs and g.numel() == 2 * w.numel()
    assert g.data_ptr() % 32 == w.data_ptr() % 32 == 0
    out = g.new_empty(2, dtype=torch.float32)
    launch(WeightScan(vecs), n, 0, g, w, out.new_empty(3 * n), out)
    return out


def refresh_fast(gu, down, schedule):
    e = gu.shape[0]
    g, w = gu.flatten(0, 1), down.flatten(0, 1)
    outer = weight_scan(g, w, 8)
    native = schedule.plan(rotation_size=16, square_weights=True).adjoint_path in (
        "strips",
        "strips_wide",
    )
    return (
        outer,
        *_square_weights(g, outer[:1], e, True, True, schedule.dx_panel),
        *_square_weights(w, outer[1:], e, False, native, schedule.down_panel),
    )


def compare(idx):
    shape, plans = schedules(idx)
    data = inputs(shape)
    gu, down = data[0][1:3]
    p = _schedule(gu, down, plans["nv"])
    ref = oracle(*data)
    base = None
    rows = {}
    for label, pack in (("mx", _pack), ("nv", refresh_fast)):
        (_, refresh, packed, g), _ = prepare("nv", p, data, ref, pack)
        if base is not None:
            for a, b in zip(base, packed, strict=True):
                torch.testing.assert_close(
                    a.view(torch.uint8), b.view(torch.uint8), atol=0, rtol=0
                )
        else:
            base = packed
        rows[label] = (WithRefresh(refresh, g[0], 1), *g[1:])
    obs = measure(rows, ("mx", "nv"), 12)
    r, s = speed(obs["groups"])
    print("compare", shape, s, flush=True)
    # speed() uses the MX/NV label convention. Both paths here are NVFP4.
    return {
        "shape": shape,
        "speedup": s,
        "ratios": r,
        **obs,
        "ms": {"current": obs["ms"]["mx"], "wide": obs["ms"]["nv"]},
        "groups": [
            [["current" if label == "mx" else "wide", *values] for label, *values in g]
            for g in obs["groups"]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = []
        for i in (3, 6, 5):
            torch.compiler.reset()
            results.append(compare(i))
            args.output.write_text(
                json.dumps(results, indent=1, allow_nan=False) + "\n"
            )
