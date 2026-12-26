"""Attribute H128 replay times with full optimizer traffic before every forward."""

import argparse
from dataclasses import replace

import torch

from .compare_situ_publish import build, check, inputs, oracle, schedules


def prepare(idx, optimizer):
    shape, plans = schedules(idx, wide=True)
    plans["nv"] = replace(plans["nv"], grouped_scales=True)
    work = inputs(shape)
    ref = oracle(*work)
    runs = {}
    for name in ("nv", "warp", "block", "joint"):
        torch.compiler.reset()
        key = "nv" if name == "nv" else "publish"
        runs[name] = build(
            key, plans, work, ref, optimizer, name == "block", name == "joint"
        )
    # The replay checks rewrite the input, route and upstream gradient.
    # Build and screen all graphs on the original oracle inputs first.
    for name in ("warp", "block", "joint"):
        for run in (runs["nv"], runs[name]):
            run.opt.restore(work[0][1:3])
        check({"nv": runs["nv"], "publish": runs[name]}, work)
    for run in runs.values():
        run.opt.restore(work[0][1:3])
        torch.manual_seed(951)
        for _ in range(6):
            run.replay()
    return work, runs


def profile(indices, optimizer):
    live = {idx: prepare(idx, optimizer) for idx in indices}
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for idx, (_, runs) in live.items():
        for name, run in runs.items():
            torch.manual_seed(952)
            for _ in range(12):
                for phase, graph in zip(("f", "b", "u"), run.graphs, strict=True):
                    with torch.cuda.nvtx.range(f"situ_{idx}_{name}_{phase}"):
                        graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optimizer", choices=("adamw", "muon"))
    parser.add_argument("indices", type=int, nargs="+")
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        profile(a.indices, a.optimizer)
