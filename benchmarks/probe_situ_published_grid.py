"""Mix square weight packing and scatter using current optimizer summaries."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cutlass
import torch
from cutlass import Int32, cute

from rtx import experimental_situ_moe as moe
from rtx.experimental_situ_step import _published_peaks, published_situ_experts
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_square_weights import SquareWeights, StreamingSquareWeights

from . import compare_situ_publish as pub
from .profile_situ_large_banks import registered
from .situ_published_overlap import prepare as late_scan


@dataclass(frozen=True)
class Grid:
    gate: SquareWeights
    down: SquareWeights
    scatter: WarpScatter
    banks: int
    tokens: int
    order: str

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.mix(x, args, m).launch(
            grid=(3 * self.banks + self.tokens, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def mix(self, x, args, m: Int32):
        g, d, r, f = args[:4]
        i = cute.arch.block_idx()[0]
        if cutlass.const_expr(
            self.order in ("scatter_last", "reverse_down", "reverse_banks")
        ):
            slot = i - 3 * self.banks
            weight = i
        elif cutlass.const_expr(self.order == "scatter_first"):
            slot = self.tokens - 1 - i
            weight = i - self.tokens
        else:
            total = 3 * self.banks + self.tokens
            a = i * self.tokens // total
            b = (i + 1) * self.tokens // total
            slot = Int32(-1)
            if a != b:
                slot = a
            weight = i - a
        if slot >= 0:
            self.scatter.scatter_warp(
                x, (f, r, *args[14:]), m, slot * 16 + cute.arch.warp_idx()
            )
        else:
            if cutlass.const_expr(self.order == "gate_first"):
                weight = (weight + self.banks) % (3 * self.banks)
            if cutlass.const_expr(self.order == "stripe"):
                if weight % 3 == 0:
                    self.down.pack_block(d, args[9:14], weight // 3)
                else:
                    self.gate.pack_block(g, args[4:9], weight - weight // 3 - 1)
            elif weight < self.banks:
                if cutlass.const_expr(self.order in ("reverse_down", "reverse_banks")):
                    weight = self.banks - 1 - weight
                self.down.pack_block(d, args[9:14], weight)
            else:
                if cutlass.const_expr(self.order == "reverse_banks"):
                    weight = 4 * self.banks - 1 - weight
                self.gate.pack_block(g, args[4:9], weight - self.banks)


@torch.library.custom_op(
    "rtx_study::situ_published_grid", mutates_args=(), device_types="cuda"
)
def combine(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    f: torch.Tensor,
    inverse: torch.Tensor,
    dx: int,
    panel: int,
    order: str,
    stream: bool,
) -> list[torch.Tensor]:
    n, d = x.shape
    e = g.shape[0]
    assert (e, n, d) in ((128, 8192, 768), (64, 4096, 1024))
    assert (
        g.shape == (e, 256, d)
        and w.shape == (e, d, 128)
        and inverse.shape == (n, 4 if e == 128 else 8)
    )
    assert (
        inverse.dtype == torch.int64
        and r.shape == (n,)
        and f.shape == (4,)
        and r.dtype == f.dtype == torch.float32
    )
    assert all(
        t.is_cuda and t.is_contiguous() and t.device == x.device
        for t in (x, g, w, r, f, inverse)
    )
    assert all(t.dtype == torch.bfloat16 and t.data_ptr() % 16 == 0 for t in (x, g, w))
    assert all(
        p == 0 or (p >= 128 and d % p == 0 and p % 128 == 0) for p in (panel, dx)
    )
    out = fake(x, g, w, r, f, inverse, dx, panel, order, stream)
    cls = StreamingSquareWeights if stream else SquareWeights
    op = Grid(
        cls(256, d, True, True, dx),
        cls(d, 128, False, True, panel),
        WarpScatter(d, inverse.shape[1]),
        e * d // 32,
        n * d // 4096,
        order,
    )
    launch(
        op, n, d, x, g, w, r, f, f[1:2], *out[:4], f[3:], *out[4:8], inverse, *out[8:]
    )
    return out


@combine.register_fake
def fake(x, g, w, r, f, inverse, dx, panel, order, stream):
    return moe._overlap_square_fake(
        x, g, w, dx, panel, False, True, 2048, True, inverse=inverse
    )[2:]


def build(key, config, work, ref, optimizer, order):
    torch.compiler.reset()
    if order is None:
        return pub.build(key, config, work, ref, optimizer, False)
    if order == "separate":
        return pub.build("publish", config, work, ref, optimizer, False, True)
    if order in ("registered", "registered_forward"):

        def invoke(x, gu, down, route, plan, peaks, joint):
            return published_situ_experts(
                x, gu, down, route, peaks, schedule=plan, reverse=order == "registered"
            )

        with patch.object(pub, "published", invoke):
            return pub.build("publish", config, work, ref, optimizer, False)
    base = pub.Update

    class Current(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            nonlocal peaks
            peaks = self.peaks

    peaks = None

    def prepare(
        x,
        g,
        w,
        dx,
        panel,
        first,
        late,
        chunk,
        compiled,
        fixed,
        block_max,
        stream_input,
        inverse,
    ):
        assert inverse is not None and not fixed
        if order in ("late", "middle", "mix"):
            return late_scan(x, g, w, *peaks, inverse, dx, panel, order, compiled)
        r, f = _published_peaks(x, *peaks, g.shape[0], compiled)
        return [r, f, *combine(x, g, w, r, f, inverse, dx, panel, order, stream_input)]

    def published(x, gu, down, route, plan, peaks, joint):
        return pub.dynamic("nv", plan, x, gu, down, route)

    with (
        patch.object(pub, "Update", Current),
        patch.object(pub, "published", published),
        patch.object(moe, "_overlap_square", prepare),
    ):
        return pub.build("publish", config, work, ref, optimizer, False)


def run(idx, optimizer, variants, pair, reverse, pressure=False):
    shape, base, mx = registered(idx)
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    candidate = replace(
        base, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
    )
    configs = {}
    runs = {}
    for key in ["nv", *variants, "mx"][:: -1 if reverse else 1]:
        order, _, width = key.partition(":")
        cfg = replace(candidate, down_panel=int(width)) if width else candidate
        plans = {"mx": mx, "nv": base if key == "nv" else cfg}
        if key in variants:
            configs[key] = asdict(cfg)
        print(idx, key, flush=True)
        runs[key] = build(
            key, plans, work, ref, optimizer, order if key in variants else None
        )
    initial = work[0][1:3]
    for key in variants:
        for arm in ("nv", key):
            runs[arm].opt.restore(initial)
        pub.check({"nv": runs["nv"], "publish": runs[key]}, work)
    for run in runs.values():
        run.opt.restore(initial)
    result = {
        "shape": shape,
        "optimizer": optimizer,
        "nv": configs[variants[0]],
        "variants": configs,
        "reverse": reverse,
        "base": asdict(base),
        "mx": mx.to_dict(),
        "checks": {k: r.checks for k, r in runs.items()},
        "capture_bytes": {k: r.peak for k, r in runs.items()},
        "screen": {k: [] for k in runs},
    }
    for i in range(10):
        for k in list(runs)[:: -1 if i % 2 else 1]:
            torch.manual_seed(860 + i)
            times = pub.clock(runs[k], 6)
            if i >= 2:
                result["screen"][k].append(times)
    for k, t in result["screen"].items():
        print(
            idx,
            k,
            [round(median(z) * 1000, 2) for z in zip(*t, strict=True)],
            flush=True,
        )
    if pair:
        assert len(variants) == 1
        winner = runs[variants[0]]
        traffic = (
            torch.zeros(64 * 1024**2, device="cuda", dtype=torch.float32)
            if pressure
            else None
        )
        if pressure:
            result["intervening_bytes"] = traffic.nbytes
        for k in ("mx", "nv") if reverse else ("nv", "mx"):
            result[k + "_pair"] = pub.measure(
                {k: runs[k], "publish": winner}, k, initial, 6, traffic
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("idx", type=int, choices=[3, 6])
    p.add_argument("optimizer", choices=["adamw", "muon"])
    p.add_argument(
        "--orders",
        nargs="+",
        default=["down_first", "gate_first", "stripe", "scatter_last", "scatter_first"],
    )
    p.add_argument("--pair", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--pressure",
        action="store_true",
        help="Touch 256 MiB between updates outside the paired timing window",
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        row = run(a.idx, a.optimizer, a.orders, a.pair, a.reverse, a.pressure)
    a.out.write_text(json.dumps(row, indent=2) + "\n")
