"""Check all 14 outputs before screening E32 preparation graphs."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import _overlap_square

from . import compare_situ_seed_banks as job
from .situ_compact_banks import use


def time_us(graph):
    left, right = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    left.record()
    for _ in range(32):
        graph.replay()
    right.record()
    right.synchronize()
    return left.elapsed_time(right) * 1000 / 32


@torch.no_grad()
def run(idx):
    shape, plan, _, _ = job.moe.config(idx)
    args, _, inv, _ = job.pair.inputs(shape)
    data = [x.detach() for x in args[:3]]
    packed = (
        *data,
        plan.dx_panel,
        plan.down_panel,
        True,
        True,
        2048,
        True,
        False,
        True,
        False,
        inv,
    )
    cases = {"prior": None}
    for width, warps in [(1024, 8), (1024, 16), (512, 16), (2048, 8), (2048, 16)]:
        for rep in (False, True):
            cases[f"{width}-{warps}-{int(rep)}"] = (width, warps, rep)
    graphs, results = {}, {}
    for name, params in cases.items():
        with use(*params) if params else nullcontext():
            _overlap_square(*packed)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, stream=torch.cuda.current_stream()):
                results[name] = _overlap_square(*packed)
            graphs[name] = gr
        for j, std in enumerate((0.0, 1e-23, 1e-6, 5.0, 0.02)):
            torch.manual_seed(837 + j)
            for t in data:
                t.normal_(std=std)
            for k in ("prior", name):
                for out in results[k]:
                    out.view(torch.uint8).fill_(165 if k == "prior" else 90)
                graphs[k].replay()
            for i, (u, v) in enumerate(
                zip(results["prior"], results[name], strict=True)
            ):
                if not torch.equal(u.view(torch.uint8), v.view(torch.uint8)):
                    raise ValueError((name, j, i))
        print(name, "byte checks passed", len(results[name]), flush=True)
    timings = {k: [] for k in graphs}
    for i in range(14):
        for name in list(graphs)[:: -1 if i % 2 else 1]:
            timings[name].append(time_us(graphs[name]))
    for k in sorted(timings, key=lambda k: median(timings[k][4:])):
        print(k, median(timings[k][4:]), flush=True)
    return {
        "shape": shape,
        "board": job.perf.job.board(),
        "timings": timings,
        "byte_checks": 5,
        "outputs": len(results["prior"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("idx", type=int, choices=(0, 5))
    p.add_argument("path", type=Path)
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        record = run(a.idx)
        with a.path.open("x") as f:
            json.dump(record, f, allow_nan=False)
