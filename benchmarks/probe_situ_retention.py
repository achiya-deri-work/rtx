"""Screen SM120 cache hints on the dynamic square scan and packing loads."""

import argparse
import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import SiTUExpertSchedule, _overlap_square
from rtx.kernels import situ_eden_peaks, situ_square_weights
from rtx.kernels.situ_eden_peaks import Peaks, _warp_max
from rtx.kernels.situ_square_weights import SquareWeights

from .compare_situ_mx import capture, inputs
from .compare_situ_step import dynamic
from .probe_situ_bank_table import whichtest


@cute.jit
def hinted(ptr, keep: cutlass.Constexpr):
    policy = "evict_last" if keep else "evict_first"
    return nvvm.inline_ptx_hl(
        "{.reg .b64 policy; createpolicy.fractional.L2::"
        + policy
        + ".b64 policy, 1.0; "
        "ld.global.L2::cache_hint.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}], policy;}",
        write_only_types=[Uint32] * 4,
        read_only_args=[ptr],
    )


@dataclass(frozen=True)
class Retain(Peaks):
    base_peak = Peaks.peak

    @cute.jit
    def peak(self, src, row, width: cutlass.Constexpr):
        if cutlass.const_expr(width == self.chunk):
            lane = cute.arch.lane_idx()
            bits = Int32(0)
            for i in cutlass.range(0, width // 256, unroll=4):
                words = hinted(src.iterator + row * width + i * 256 + lane * 8, True)
                for j in cutlass.range_constexpr(4):
                    word = Int32(words[j])
                    bits = cutlass.max(bits, word & 0x7FFF)
                    bits = cutlass.max(bits, (word >> 16) & 0x7FFF)
            return _warp_max(bits << 16).bitcast(Float32)
        else:
            return self.base_peak(src, row, width)


@dataclass(frozen=True)
class Release(SquareWeights):
    @cute.jit
    def encode_tile(self, x, outer, r0, c0, wid, lane):
        row = r0 + wid // 4 * 16 + lane % 16
        col = c0 + wid % 4 * 16 + lane // 16 * 8
        words = hinted(x.iterator + row * self.width + col, False)
        v = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            v[2 * j] = Float32(Uint16(words[j]).bitcast(BFloat16))
            v[2 * j + 1] = Float32(Uint16(words[j] >> 16).bitcast(BFloat16))
        return self.encode46(v, outer[0], True)


@contextmanager
def policy(label):
    with (
        patch.object(
            situ_eden_peaks, "Peaks", Retain if label in ("keep", "both") else Peaks
        ),
        patch.object(
            situ_square_weights,
            "SquareWeights",
            Release if label in ("drop", "both") else SquareWeights,
        ),
    ):
        yield


def check(idx):
    shape, plan, _ = whichtest(idx)
    args, *_ = inputs(shape)
    data = [t.detach() for t in args[:3]]
    params = (
        *data,
        plan["dx_panel"] or 0,
        plan["down_panel"],
        idx != 3,
        True,
        2048,
        True,
        False,
        True,
    )
    graphs = {}
    outs = {}
    for key in ("base", "keep", "drop", "both"):
        with policy(key):
            _overlap_square(*params)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                outs[key] = _overlap_square(*params)
            graphs[key] = g
    for seed, std in enumerate((0, 1e-23, 1.0, 0.02), 380):
        torch.manual_seed(seed)
        for x in data:
            x.normal_(std=std)
        for k, gr in graphs.items():
            for t in outs[k]:
                t.view(torch.uint8).fill_(90 if k == "base" else 165)
            gr.replay()
            for t, b in zip(outs[k], outs["base"], strict=True):
                if not torch.equal(t.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError((idx, k, seed))
    sweep = torch.empty(64 * 1024**2, device="cuda", dtype=torch.float32)
    rng = random.Random(458)
    samples = {}
    for cold in (False, True):
        samples["cold" if cold else "warm"] = values = {k: [] for k in graphs}
        for i in range(28):
            for k in rng.sample(list(graphs), len(graphs)):
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                if cold:
                    sweep.fill_(i + 0.5)
                else:
                    graphs[k].replay()
                n = 1 if cold else 12
                a.record()
                for _ in range(n):
                    graphs[k].replay()
                b.record()
                b.synchronize()
                if i >= 4:
                    values[k].append(a.elapsed_time(b) * 1000 / n)
        print(
            idx,
            "cold" if cold else "warm",
            {k: round(median(v), 2) for k, v in values.items()},
            flush=True,
        )
    return {"shape": shape, "us": samples}


def counters(idx, reverse=False):
    """Profile one forward after a full training pass in each schedule."""
    shape, raw, _ = whichtest(idx)
    args, ids, inv, dy = inputs(shape)
    graphs = []
    for suffix in ("_stream", "_cta") if reverse else ("_cta", "_stream"):
        plan = SiTUExpertSchedule(
            **(raw | {"overlap_scan": raw["overlap_scan"] + suffix})
        )

        def layer(x, g, w, v, plan=plan):
            return dynamic("nv", plan, x, g, w, (ids, v, inv))

        torch.compiler.reset()
        graphs.append(capture(layer, args, dy))
    for f, b, *_ in graphs:
        torch.manual_seed(717)
        f.replay()
        b.replay()
    torch.testing.assert_close(graphs[0][2:], graphs[1][2:], atol=0, rtol=0)
    for f, b, *_ in graphs:
        for _ in range(8):
            f.replay()
            b.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        f.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--counters", action="store_true")
    p.add_argument("--layer", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        if a.counters:
            if len(a.indices) != 1:
                p.error("Use a single shape for counters")
            counters(a.indices[0], a.reverse)
            raise SystemExit
        rows = []
        for i in a.indices:
            if a.layer:
                from .probe_situ_static_finish import run

                policies = {k: partial(policy, k) for k in ("keep", "drop", "both")}
                rows.append(run(i, a.reverse, contexts=policies))
            else:
                rows.append(check(i))
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
