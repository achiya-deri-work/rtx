"""Measure E32 preparation, gradient overlap and the live graph footprint."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_situ_compact_banks as study


def build(idx, *, dy_study=False, x_study=False, tail_study=False):
    shape, nv, mx, _ = study.job.moe.config(idx)
    args, ids, inv, dy = study.pair.inputs(shape)
    ref = study.pair.oracle(args, ids, inv, dy)
    saved_x, saved = args[0].detach().clone(), dy.clone()
    graphs, stats = {}, {}
    labels = ("prior", "mx", "compact", "dx", "dw")
    if dy_study:
        assert idx == 0
        labels = ("prior", "direct", "parallel")
    if x_study:
        assert idx == 0
        labels = ("prior", "early")
    if tail_study:
        labels = ("prior", "tail")
    for label in labels:
        role = label if label in ("prior", "mx") else "nv"
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        graph, counts = study.capture(
            idx,
            role,
            mx if role == "mx" else nv,
            args,
            ids,
            inv,
            dy,
            "tail" if tail_study else "early" if x_study else label,
        )
        graphs[label] = graph
        torch.cuda.synchronize()
        captured = torch.cuda.memory_allocated()
        torch.manual_seed(321)
        times, scores = study.pair.screen(graph, ref)
        if role == "nv":
            study.job.exact({"prior": graphs["prior"], "nv": graph}, args, dy)
            torch.manual_seed(711)
            with torch.no_grad():
                args[0].copy_(saved_x)
                dy.copy_(saved)
        torch.cuda.synchronize()
        live = torch.cuda.memory_allocated()
        for _ in range(32):
            graph[0].replay()
            graph[1].replay()
        torch.cuda.synchronize()
        growth = torch.cuda.memory_allocated() - live
        assert growth == 0
        stats[label] = {
            "counts": counts,
            "resident_delta": captured - before,
            "growth": growth,
            "screen_ms": times,
            "scores": scores,
        }
        print(idx, label, stats[label], flush=True)
    return graphs, (args, ids, inv, dy), stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("idx", type=int, choices=(0, 5))
    studies = p.add_mutually_exclusive_group()
    studies.add_argument("--dy-study", action="store_true")
    studies.add_argument("--x-study", action="store_true")
    studies.add_argument("--tail-study", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        graphs, data, stats = build(
            a.idx, dy_study=a.dy_study, x_study=a.x_study, tail_study=a.tail_study
        )
        with a.out.open("x") as f:
            json.dump(stats, f, allow_nan=False)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for _ in range(12):
            for name, (fwd, bwd, *_) in graphs.items():
                for phase, g in (("f", fwd), ("b", bwd)):
                    with torch.cuda.nvtx.range(f"situ_{a.idx}_{name}_{phase}"):
                        g.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
