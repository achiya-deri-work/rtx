"""Screen exact forward schedules through the first product before compiled training."""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import torch

from rtx import experimental_situ_step as step
from rtx.experimental_situ_eden import _product

from . import compare_situ_publish as pub
from .situ_e32_prefix import prefix
from .tune_situ_publish_split import case


def choices(idx):
    reverse = idx == 0
    return [
        {"mode": mode, "warps": warps, "reverse": direction, "early_quarters": q}
        for mode in ("base", "packed", "joint", "input", "bank")
        for warps in ((4,) if mode in ("base", "packed") else (4, 16))
        for direction in (reverse, not reverse)
        for q in (1, 0, 4)
    ]


def launch(args, plan, peaks, option):
    x, g, w, inv = args
    mode, early, reverse = option["mode"], option["early_quarters"], option["reverse"]
    gate = plan.gate if early < 4 else ""
    if mode == "base":
        r, f = step._published_peaks(x, *peaks, 32, True)
        out = [
            r,
            f,
            *step._published_grid(
                x,
                g,
                w,
                r,
                f,
                inv,
                plan.dx_panel,
                plan.down_panel,
                reverse,
                False,
                early,
                gate,
            ),
        ]
    else:
        out = prefix(
            x,
            g,
            w,
            *peaks,
            inv,
            plan.dx_panel,
            plan.down_panel,
            reverse,
            early,
            gate,
            mode,
            option["warps"],
            True,
        )
    if not gate:
        out.extend(
            _product(
                out[10],
                out[2],
                out[11],
                out[3],
                out[1][:2],
                [out[12]],
                "gate_" + plan.gate + "_row",
                16,
                experts=32,
            )
        )
    return out


def measure(graph):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(16):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 16


@torch.no_grad()
def screen(idx, reverse):
    shape, plan = case(idx)
    (x, g, w, _), _, inv, _ = pub.inputs(shape)
    args = x, g, w, inv
    peaks = pub.summaries((g, w))
    options = choices(idx)
    graphs = {}
    begin = time.perf_counter()
    for i in range(len(options))[:: -1 if reverse else 1]:
        opt = options[i]
        print(i, opt, flush=True)
        launch(args, plan, peaks, opt)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = launch(args, plan, peaks, opt)
        graphs[i] = graph, out
    for std in (0.0, 1e-23, 1.0, 2.0):
        x.normal_(std=std)
        g.normal_(std=std * 0.01)
        w.normal_(std=std * 0.01)
        inv.copy_(inv.roll(1, 0))
        for p, new in zip(peaks, pub.summaries((g, w)), strict=True):
            p.copy_(new)
        ref = launch(args, plan, peaks, options[0])
        for i, (graph, out) in graphs.items():
            for t in out:
                t.view(torch.uint8).fill_(123)
            graph.replay()
            for j, (a, b) in enumerate(zip(out, ref, strict=True)):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                    i,
                    j,
                    options[i],
                    std,
                )
    times = [[] for _ in options]
    rng = random.Random(1721 + int(reverse))
    for trial in range(-3, 20):
        for i in rng.sample(list(graphs), len(graphs)):
            us = measure(graphs[i][0])
            if trial >= 0:
                times[i].append(us)
    rows = sorted(
        [
            {"config": c, "us": median(t), "samples": t}
            for c, t in zip(options, times, strict=True)
        ],
        key=lambda r: r["us"],
    )
    for mode in ("base", "packed", "joint", "input", "bank"):
        best = next(r for r in rows if r["config"]["mode"] == mode)
        print(mode, best["config"], best["us"], flush=True)
    return {
        "index": idx,
        "shape": shape,
        "seconds": time.perf_counter() - begin,
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", type=int, default=[0, 5])
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    doc = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": args.reverse,
        "results": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in args.ids:
            doc["results"].append(screen(idx, args.reverse))
            args.out.write_text(json.dumps(doc, indent=2) + "\n")
