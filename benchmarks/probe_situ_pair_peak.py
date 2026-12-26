"""Screen packed BF16 maxima on the dynamic H128 layer's actual preparation grids.

Warp lane l reads eight consecutive BF16s starting at 256*i+8*l. HMNMX2
reduces the even and odd subsequences separately before the integer warp max.
Signs from the XOR are ignored. No changes to CTA or launch synchronization.
The mixed CTA grid still publishes token and bank maxima to separate words.
"""

import argparse
import json
import random
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _overlap_square
from rtx.kernels import situ_eden_peaks, situ_overlap
from rtx.kernels.situ_eden_peaks import Peaks, _warp_max

from .compare_situ_one_pass import config, inputs


class Pair(Peaks):
    integer = False
    vec = 4

    @cute.jit
    def peak(self, src, row, width: cutlass.Constexpr):
        # These private screen geometries are aligned to at least 256 values.
        lane = cute.arch.lane_idx()
        size = self.vec if cutlass.const_expr(width % 512 == 0) else 4
        for i in cutlass.range_constexpr(width // (size * 64)):
            start = row * width + (i * 32 + lane) * size * 2
            if cutlass.const_expr(size == 4):
                words = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[src.iterator + start],
                )
            else:
                words = nvvm.inline_ptx_hl(
                    "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                    write_only_types=[Uint32] * 8,
                    read_only_args=[src.iterator + start],
                )
            for j in cutlass.range_constexpr(size):
                w = words[j]
                if cutlass.const_expr(self.integer):
                    w = w & Uint32(0x7FFF7FFF)
                if cutlass.const_expr(i == 0 and j == 0):
                    val = w
                elif cutlass.const_expr(self.integer):
                    val = nvvm.inline_ptx_hl(
                        "max.u16x2 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Uint32],
                        read_only_args=[val, w],
                    )
                else:
                    val = nvvm.inline_ptx_hl(
                        "max.NaN.xorsign.abs.bf16x2 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Uint32],
                        read_only_args=[val, w],
                    )
        bits = Int32(val & Uint32(0x7FFF7FFF))
        return _warp_max(cutlass.max(bits & 0xFFFF, bits >> 16) << 16).bitcast(Float32)


class Wide(Pair):
    vec = 8


class Integer(Pair):
    integer = True


class WideInteger(Integer):
    vec = 8


VARIANTS = {
    "base": Peaks,
    "pair": Pair,
    "wide": Wide,
    "int": Integer,
    "wideint": WideInteger,
}


class Together(situ_overlap.CompactScan):
    """Generalized screen for H128. The existing code specializes on E32."""

    def __post_init__(self):
        if self.peaks.h != 128 or self.peaks.k % 256 or self.tokens % 16:
            raise ValueError("Full scatter tiles required")
        if self.peaks.o * 128 % (self.width * self.warps):
            raise ValueError("Full bank tiles required")
        if self.x_groups + 3 * self.groups > self.first_count:
            raise ValueError("Insufficient partials")


COMBINED = {
    f"{name}_{width}_{warps}": (cls, width, warps)
    for name, cls in (("base", Peaks), ("pair", Pair))
    for width, warps in ((1024, 8), (2048, 8), (1024, 16), (2048, 16))
}


@contextmanager
def use(key):
    with ExitStack() as stack:
        if key in COMBINED:
            cls, width, warps = COMBINED[key]
            op = partial(Together, width=width, warps=warps)
            stack.enter_context(patch.object(situ_overlap, "ScatterOverlap", op))
        else:
            cls = VARIANTS[key]
        stack.enter_context(patch.object(situ_eden_peaks, "Peaks", cls))
        yield


def case(idx):
    shape, plan, mx, _ = config(idx)
    if idx == 5:
        plan = replace(plan, overlap_scan="compact_cta")
    return shape, plan, mx


def check(idx, reverse, combined=False):
    shape, plan, _ = case(idx)
    if combined:
        plan = replace(plan, joint_scatter=True)
    args, _, inv, _ = inputs(shape)
    data = [t.detach() for t in args[:3]]
    if any(x.data_ptr() % 32 for x in data):
        raise ValueError("Wide scan requires 32-byte alignment")
    schedule = plan.overlap_scan
    params = (
        *data,
        plan.dx_panel,
        plan.down_panel,
        schedule.startswith("gate") or schedule == "compact_cta",
        True,
        2048,
        True,
        False,
        True,
        schedule.endswith("_stream"),
        inv if plan.joint_scatter else None,
        schedule == "compact_cta",
    )
    graphs = {}
    outs = {}
    keys = ["base", *COMBINED] if combined else list(VARIANTS)
    for key in reversed(keys) if reverse else keys:
        with use(key):
            _overlap_square(*params)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                outs[key] = _overlap_square(*params)
            graphs[key] = g
    for i, std in enumerate((0.0, 1e-23, 1.0, 0.02)):
        torch.manual_seed(826 + i)
        for x in data:
            x.normal_(std=std)
        for key in keys:
            for out in outs[key]:
                out.view(torch.uint8).fill_(90 if key == "base" else 165)
            graphs[key].replay()
            for t, (u, v) in enumerate(zip(outs["base"], outs[key], strict=True)):
                if not torch.equal(u.view(torch.uint8), v.view(torch.uint8)):
                    raise ValueError((idx, i, key, t))
    sweep = torch.empty(64 * 1024**2, device="cuda")
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rng = random.Random(715)
    results = {}
    for mode, reps in [("warm", 16), ("sweep", 1)]:
        results[mode] = values = {k: [] for k in graphs}
        for i in range(28):
            for k in rng.sample(list(graphs), len(graphs)):
                if reps == 1:
                    sweep.fill_(i + 0.5)
                else:
                    graphs[k].replay()
                a.record()
                for _ in range(reps):
                    graphs[k].replay()
                b.record()
                b.synchronize()
                if i >= 4:
                    values[k].append(a.elapsed_time(b) * 1000 / reps)
        print(
            idx, mode, {k: round(median(t), 3) for k, t in values.items()}, flush=True
        )
    return {
        "shape": shape,
        "schedule": schedule,
        "outputs": len(outs["base"]),
        "us": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--combined", action="store_true")
    a = p.parse_args()
    doc = {
        "device": torch.cuda.get_device_name(0),
        "weight_preparation": "fresh_square_in_forward",
        "optimizer_included": False,
        "reverse": a.reverse,
        "cases": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (6, 3, 1) if a.combined else (3, 6, 5, 0, 1):
            doc["cases"].append(check(i, a.reverse, a.combined))
            a.dest.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
