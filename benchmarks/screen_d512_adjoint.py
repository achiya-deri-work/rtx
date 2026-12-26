"""Replay the hidden-gradient GEMM and paired derivative on fixed inputs."""

import argparse
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import compare_d512_directions as study
from . import d512_adjoint as layer


def build(fn):
    for _ in range(2):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        out = fn()
    return g, out


def screen(data, m):
    args = data[:6]
    base = layer.nv._product(*data)
    variants = [(0, False, False)] + [
        (rows, c, s)
        for rows in (m, 8192, 4096, 2048)
        if rows <= m
        for c, s in [(False, False), (True, False), (True, True)]
    ]
    graphs = {}
    for p in dict.fromkeys(variants):
        fn = lambda p=p: layer.panel(*args, *p) if p[0] else layer.nv._product(*data)
        g, out = build(fn)
        g.replay()
        if not all(torch.equal(x, y) for x, y in zip(base, out, strict=True)):
            raise RuntimeError(("Changed operand", p))
        graphs[p] = (g, out)
    records = {p: [] for p in graphs}
    for it in range(10):
        for p in list(graphs)[:: 1 - 2 * (it % 2)]:
            g = graphs[p][0]
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(15):
                g.replay()
            b.record()
            b.synchronize()
            if it > 1:
                records[p].append(a.elapsed_time(b) * 1000 / 15)
    results = []
    for p, t in records.items():
        print(p, round(median(t), 2), flush=True)
        results.append({"plan": p, "us": t})
    return results


def run(refpath, dest):
    ref, plans, hashes = study.frozen.load(
        refpath, study.ROOT / "trials" / refpath.stem
    )
    if ref["board"] != study.perf.job.board():
        raise ValueError("Wrong GPU")
    m = ref["setup"]["batch"] * 512
    args, _, (dy,) = study.frozen.tuning.inputs("nv", "situ", m, 512, 1280, 873)
    fn = study.dense_fn("nv", "situ", plans["nv"]["situ"], ref, m)
    calls = []
    old = layer.nv._product

    def record(*a, **kw):
        if a[6] == "adjoint_paired_wide":
            calls.append(a)
        return old(*a, **kw)

    with study.space.dispatch(plans), patch.object(layer.nv, "_product", record):
        torch.autograd.grad(fn(*args), args, dy)
    (call,) = calls
    result = screen(call, m)
    with dest.open("x") as f:
        json.dump(
            {"tokens": m, "board": ref["board"], "trials": hashes, "results": result},
            f,
            allow_nan=False,
            indent=1,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    study.perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), study.perf.batch.mixed.experiment():
        run(a.reference, a.dest)
