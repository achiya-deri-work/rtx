"""Screen independent X preparation in the actual compiled E32 backward."""

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from . import compare_situ_compact_banks as study
from .situ_early_x import PLACEMENT, EarlySeeds


def graphs(args, ids, inv, dy, plan, variants):
    def layer(x, g, w, v):
        return study.job.moe.dynamic("nv", plan, x, g, w, (ids, v, inv))

    torch.compiler.reset()
    torch.manual_seed(321)
    rewrite = EarlySeeds(prefix=variants[0].count("_") == 1)
    with config.patch(
        post_grad_custom_pre_pass=rewrite, fx_graph_cache=False, fallback_random=False
    ):
        fn = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        stream = torch.cuda.current_stream()
        for key in variants:
            token = PLACEMENT.set(key)
            try:
                for _ in range(2):
                    torch.autograd.grad(fn(*args), args, dy)
                assert rewrite.hits == 1
                f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(f, stream=stream):
                    y = fn(*args)
                with torch.cuda.graph(b, stream=stream):
                    grad = torch.autograd.grad(y, args, dy)
            finally:
                PLACEMENT.reset(token)
            yield key, (f, b, y, grad)


def screen(arms):
    times = {k: [] for k in arms}
    rng = random.Random(916)
    for j in range(18):
        for key in rng.sample(list(arms), len(arms)):
            f, b = arms[key][:2]
            a, c = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(24):
                f.replay()
                b.replay()
            c.record()
            c.synchronize()
            if j >= 4:
                times[key].append(a.elapsed_time(c) * 1000 / 24)
    print(sorted((round(median(v), 2), k) for k, v in times.items()))
    return times


def probe(prefix=False):
    shape, nv, _, _ = study.job.moe.config(0)
    args, ids, inv, dy = study.pair.inputs(shape)
    nv = replace(nv, dy_tile="64x64x128_parallel")
    prior, _ = study.capture(0, "prior", nv, args, ids, inv, dy, "parallel")
    arms = {"prior": prior}
    variants = [
        f"{mode}_{c}_{t}"
        for c, t in ((64, 256), (32, 128), (64, 128))
        for mode in ("serial", "products", "pack", "hidden", "after")
    ]
    if prefix:
        variants = [
            f"{mode}_{count}"
            for count in (2, 4, 8, 12, 16, 20, 24, 28)
            for mode in ("hidden", "products", "pack")
        ]
    for key, graph in graphs(args, ids, inv, dy, nv, variants):
        study.job.exact({"prior": prior, "nv": graph}, args, dy)
        print("exact", key)
        arms[key] = graph
    with torch.no_grad():
        torch.manual_seed(825)
        args[0].normal_()
        dy.normal_()
    times = screen(arms)
    study.change(shape, ids, inv, args, dy)
    for graph in list(arms.values())[1:]:
        study.job.exact({"prior": prior, "nv": graph}, args, dy)
    return {
        "board": study.job.perf.job.board(),
        "shape": shape,
        "times_us": times,
        "exact": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--prefix", action="store_true")
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        report = probe(a.prefix)
        with a.path.open("x") as f:
            json.dump(report, f, allow_nan=False)
