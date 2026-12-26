"""Incremental allocation of one compiled H128 training call on fixed assignments."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .compare_situ_mx import inputs
from .compare_situ_pack_tiles import registered_tiles
from .compare_situ_step import dynamic, schedules


def profile(idx):
    shape, plans = schedules(idx, wide=True)
    args, ids, inv, dy = inputs(shape)
    x, z = registered_tiles(idx)
    base = replace(plans["nv"], grouped_scales=True, x_tile=x, z_tile=z)
    direct = replace(base, scatter_dy=True, dy_tile="64x64x256")
    report = {
        "shape": shape,
        "control": asdict(base),
        "trial": asdict(direct),
        "samples": [],
    }
    for name, plan in [("base", base), ("direct", direct), ("mx", plans["mx"])]:

        def run(x, g, w, v, plan=plan, name=name):
            return dynamic(name, plan, x, g, w, (ids, v, inv))

        fn = torch.compile(
            run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for _ in range(3):
            torch.autograd.grad(fn(*args), args, dy)
        torch.cuda.synchronize()
        for _ in range(3):
            start = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            y = fn(*args)
            torch.cuda.synchronize()
            fwd = torch.cuda.max_memory_allocated() - start
            retained = torch.cuda.memory_allocated() - start
            torch.cuda.reset_peak_memory_stats()
            grads = torch.autograd.grad(y, args, dy)
            torch.cuda.synchronize()
            bwd = torch.cuda.max_memory_allocated() - start
            del grads, y
            assert torch.cuda.memory_allocated() == start
            report["samples"].append(
                {
                    "arm": name,
                    "forward_peak": fwd,
                    "at_forward_exit": retained,
                    "backward_peak": bwd,
                }
            )
        print(idx, name, fwd, retained, bwd, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            torch.compiler.reset()
            rows.append(profile(i))
            a.out.write_text(json.dumps(rows, indent=1) + "\n")
