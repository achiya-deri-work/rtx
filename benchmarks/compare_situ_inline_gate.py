"""Hold out full-layer CUDA graph timings from plan selection for small expert pools."""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import torch

from rtx._frozen_situ import ForwardPlan, FrozenMX, FrozenNV, _plans

from .compare_situ_stripes import inputs, mx_experts
from .probe_situ_inline_gate import SHAPES
from .situ_inline_gate import run

CASES = (
    SHAPES
    + [(32, c, 4, 512, 128) for c in (64, 128, 256, 512, 1024)]
    + [(128, 32, 4, 768, 128), (32, 12, 4, 512, 128)]
)
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def measure(graph, reps):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(8):
        graph.replay()
    a.record()
    for _ in range(reps):
        graph.replay()
    b.record()
    b.synchronize()
    return 1000 * a.elapsed_time(b) / reps


def capture(fn, *args, copies=1, **kw):
    for _ in range(3):
        fn(*args, **kw)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(copies):
            y = fn(*args, **kw)
    return g, y


def build(idx, reverse, copies):
    shape = CASES[idx]
    print("building", shape, flush=True)
    (x, g, w, v), ids, inv, _ = inputs(shape)
    bank = FrozenNV(g, w)
    mx = [FrozenMX(g, w, mx_experts(i, shape[1])) for i in range(2)]
    args = x, ids, v, inv
    plans = list(_plans(x, ids, inv))
    if shape[1] <= 48 and len(x) <= 512 and ForwardPlan("short_direct") not in plans:
        plans.append(ForwardPlan("short_direct"))
    configs = {
        p.gate
        + ("_scatter" if p.scatter else "")
        + ("_grouped" if p.grouped_scales else ""): (bank, (*args, p), {})
        for p in plans
    }
    prior = list(configs)
    for kind in ["whole", "inline"]:
        if kind == "inline" and shape[1] > 48:
            continue
        for u in (2, 4):
            configs[f"{kind}{u}"] = (
                run,
                (bank, *args, 16, u),
                {"whole": kind == "whole"},
            )
    for i, b in enumerate(mx):
        configs[f"mx{i}"] = (b, args, {})
    names = list(configs)
    if reverse:
        names.reverse()
    graphs = {
        k: capture(configs[k][0], *configs[k][1], copies=copies, **configs[k][2])
        for k in names
    }
    for scale in (0.0, 0.01, 4.0, 1.0):
        x.normal_(std=scale)
        v.uniform_()
        ids.add_(1).remainder_(len(x))
        inv.copy_(inv.roll(1, 0))
        y = bank(*args)
        for key, (graph, out) in graphs.items():
            graph.replay()
            if not key.startswith("mx"):
                torch.testing.assert_close(
                    y, out, atol=0, rtol=0, msg=lambda m, key=key: key + " " + m
                )
            assert out.isfinite().all()
    rng = random.Random(991)
    times = {k: [] for k in names}
    for i in range(6):
        for k in rng.sample(names, len(names)):
            val = measure(graphs[k][0], 128 // copies) / copies
            if i:
                times[k].append(val)
    selected = {
        name: min(keys, key=lambda k: median(times[k]))
        for name, keys in (
            ("A", prior),
            ("B", [k for k in names if k.startswith("whole")]),
            ("M", ["mx0", "mx1"]),
        )
    }
    if shape[1] <= 48:
        selected["I"] = min(
            (k for k in names if k.startswith("inline")), key=lambda k: median(times[k])
        )
    print(
        shape,
        selected,
        {k: round(median(times[v]), 3) for k, v in selected.items()},
        flush=True,
    )
    return {
        "shape": shape,
        "index": idx,
        "screen_us": times,
        "selected": selected,
        "groups": [],
    }, (args, bank, mx, {k: graphs[v] for k, v in selected.items()})


@torch.inference_mode()
def trial(args, builder=build):
    report = {
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "repeats": args.repeats,
        "copies": args.copies,
        "reverse": args.reverse,
        "rows": [],
    }
    runs = []
    for idx in args.ids:
        row, keep = builder(idx, args.reverse, args.copies)
        runs.append(keep)
        report["rows"].append(row)
        args.out.write_text(json.dumps(report, allow_nan=False, indent=2))
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        if args.reverse:
            order = order.translate(str.maketrans("AB", "BA"))
        for j in range(len(runs)) if i % 2 == 0 else reversed(range(len(runs))):
            graphs = runs[j][-1]
            side = "MI" if "I" in graphs else "M"
            left = side + side[::-1]
            sequence = left + order + left[::-1]
            if i % 2:
                sequence = (
                    sequence.translate(str.maketrans("MI", "IM"))
                    if len(side) == 2
                    else sequence
                )
            for g, _ in graphs.values():
                for _ in range(32):
                    g.replay()
            samples = {k: [] for k in graphs}
            for k in sequence:
                samples[k].append(measure(graphs[k][0], args.repeats) / args.copies)
            report["rows"][j]["groups"].append({"order": sequence, "us": samples})
        args.out.write_text(json.dumps(report, allow_nan=False, indent=2))
        print("finished", i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--repeats", type=int, default=256)
    p.add_argument("--copies", type=int, choices=(1, 8), default=1)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        trial(a)
