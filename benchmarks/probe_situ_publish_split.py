"""Search how much of the down bank to pack before gate/up with published peaks."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_eden import _product
from rtx.experimental_situ_step import (
    _published_grid,
    _published_peaks,
)

from .compare_situ_gate_pack import plans
from .compare_situ_publish import inputs, summaries


def prepare(x, g, w, inv, peaks, plan, reverse, quarters):
    e = g.shape[0]
    r, f = _published_peaks(x, *peaks, e, True)
    out = _published_grid(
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
        quarters,
        plan.gate if quarters < 4 else "",
    )
    if quarters == 4:
        out.extend(
            _product(
                out[8],
                out[0],
                out[9],
                out[1],
                f[:2],
                [out[10]],
                "gate_" + plan.gate + "_row",
                16,
                experts=e,
            )
        )
    return [r, f, *out]


@torch.no_grad()
def check(idx, reverse):
    shape, base, _ = plans(idx)
    args, _, inv, _ = inputs(shape)
    x, g, w = [t.detach() for t in args[:3]]
    peaks = summaries((g, w))
    keys = [
        (gate, rev, q)
        for gate in dict.fromkeys(("fma", base.gate))
        for rev in (False, True)
        for q in (4, 0, 1, 2, 3)
    ]
    tasks = {}
    for gate, rev, q in keys[::-1] if reverse else keys:
        k = f"{gate}-{int(rev)}-{q}"
        call = (x, g, w, inv, peaks, replace(base, gate=gate), rev, q)
        prepare(*call)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = prepare(*call)
        tasks[k] = (graph, out)
    for i, std in enumerate((0.0, 1e-23, 1.0, 0.02)):
        torch.manual_seed(72 + i)
        x.normal_()
        g.normal_(std=std)
        w.normal_(std=std)
        inv.copy_(torch.randperm(inv.numel(), device=x.device).view_as(inv))
        for p, t in zip(peaks, summaries((g, w)), strict=True):
            p.copy_(t)
        for k, (graph, out) in tasks.items():
            for t in out:
                t.view(torch.uint8).fill_(165 if k.endswith("-4") else 90)
            graph.replay()
        for k, (_, out) in tasks.items():
            ref = tasks[k.split("-")[0] + "-0-4"][1]
            assert len(out) == 17
            for j, (a, b) in enumerate(zip(out, ref, strict=True)):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (k, j, i)
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    sweep = torch.empty(64 * 1024**2, device=x.device)
    times = {}
    for label, reps in (("hot", 16), ("cold", 1), ("updated", 1)):
        t = times[label] = {k: [] for k in tasks}
        for i in range(28):
            for k in reversed(tasks) if i % 2 else tasks:
                graph = tasks[k][0]
                if label == "cold":
                    sweep.fill_(0.5)
                elif label == "updated":
                    g.add_(0.0)
                    w.add_(0.0)
                else:
                    graph.replay()
                a.record()
                for _ in range(reps):
                    graph.replay()
                b.record()
                b.synchronize()
                if i >= 4:
                    t[k].append(1000 * a.elapsed_time(b) / reps)
        print(
            idx,
            label,
            sorted((round(median(v), 2), k) for k, v in t.items())[:5],
            flush=True,
        )
    return {"index": idx, "shape": shape, "us": times}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    doc = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": a.reverse,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            doc["rows"].append(check(idx, a.reverse))
            a.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
