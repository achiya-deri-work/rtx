"""Screen exact E32 saved-history schedules over a full Sinkhorn backward."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from rtx.kernels import routing_sequence as sequence

original = sequence.compile_fixed


def compile_pair(n, e, k, length, steps, threads, groups, backward, plan):
    return original(n, e, k, length, steps, threads, groups, backward, gradient=plan)


def run(n=8192, e=32, steps=5, length=512, replicate=False):
    torch.manual_seed(943)
    args = n, e, 4, length, steps, 128, 4, True
    x = torch.randn(n * e, device="cuda")
    saved = torch.rand(2 * steps * n * e, device="cuda")
    dummy = x.new_empty(1)
    plans = [
        None,
        *[
            (g, c)
            for g in (1, 2, 4)
            for c in (0, 1, 2, 4, 8, 16)
            if not c or length // 32 % c == 0
        ],
    ]
    if replicate:
        plans = [
            None,
            (4, 0),
            *[
                (g, c, True)
                for g in (2, 4, 8)
                for c in (0, 2, 4, 8, 16)
                if not c or length // 32 % c == 0
            ],
        ]
    graphs = {}
    start = perf_counter()
    for plan in plans:
        rows, cols = compile_pair(*args, plan)
        a, z = torch.empty_like(x), torch.empty_like(x)
        cols(x, dummy, dummy, saved, a, x, 0)
        rows(a, dummy, dummy, saved, z, 0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            u = x
            for i in reversed(range(steps)):
                cols(u, dummy, dummy, saved, a, u, i)
                rows(a, dummy, dummy, saved, z, i)
                u = z
        graphs["base" if plan is None else "_".join(map(str, plan))] = (graph, a, z)
    torch.cuda.synchronize()
    setup = perf_counter() - start
    for std in (0.0, 1e-4, 1.0, 100.0, 0.01):
        x.normal_(std=std)
        saved.uniform_()
        for name, (graph, a, z) in graphs.items():
            a.fill_(float("nan"))
            z.fill_(float("nan"))
            graph.replay()
            assert a.isfinite().all() and z.isfinite().all()
            assert torch.equal(a, graphs["base"][1]) and torch.equal(
                z, graphs["base"][2]
            ), name
    rng = random.Random(743)
    left, right = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = {k: [] for k in graphs}
    for i in range(28):
        for name in rng.sample(list(graphs), len(graphs)):
            graph = graphs[name][0]
            graph.replay()
            left.record()
            for _ in range(32):
                graph.replay()
            right.record()
            right.synchronize()
            if i >= 4:
                times[name].append(left.elapsed_time(right) * 1000 / 32)
    print(sorted((round(median(v), 3), k) for k, v in times.items()), flush=True)
    return {
        "geometry": args,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "setup": setup,
        "us": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replicate", action="store_true")
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        record = {str(n): run(n=n, replicate=a.replicate) for n in (8192, 16384, 32768)}
    with a.out.open("x") as f:
        json.dump(record, f, allow_nan=False)
