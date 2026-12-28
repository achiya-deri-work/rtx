"""Matched H256 SiTU graph replay with both optimizer-owned weight banks.

The routes, stochastic draws and upstream gradient are fixed within each
correctness comparison. Timing covers forward and backward after publication.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_eden import _DENSE_FIELDS, _Dual128Plan
from rtx.experimental_situ_moe import SHARED_SCHEDULE
from rtx.optim._experts import Pair
from rtx.optim._layers import Dense
from rtx.optim._shared import Shared

from .compare_fused_situ_eden import measure
from .packed_h256 import make, sample


def capture(call, edges, dy):
    def run():
        y = call()
        return y, torch.autograd.grad(y, edges, dy)

    for _ in range(2):
        run()
    f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(f, stream=torch.cuda.current_stream()):
        y = call()
    f.replay()
    with torch.cuda.graph(b, stream=torch.cuda.current_stream()):
        grads = torch.autograd.grad(y, edges, dy)
    return f, b, y, grads


def compare(before, after):
    for seed in (712, 829, 930):
        outputs = []
        for f, b, y, grads in (before, after):
            torch.manual_seed(seed)
            f.replay()
            b.replay()
            outputs.append((y, *grads, torch.cuda.get_rng_state()))
        for j, (a, b) in enumerate(zip(*outputs, strict=True)):
            if not torch.equal(a, b):
                raise AssertionError((seed, j, (a != b).sum().item()))
    record = measure({"old": before, "new": after}, ("old", "new"), 8)
    ratios = []
    for group in record["groups"]:
        ratios.append([
            median(t[j] for t in group if t[0] == "old")
            / median(t[j] for t in group if t[0] == "new")
            for j in (1, 2, 3)
        ])
    record["ratios"] = ratios
    record["speedups"] = [1 / median(1 / r for r in col) for col in zip(*ratios, strict=True)]
    return record


def run(c, warps, threads):
    args, ids, inverse, dy = sample(100, c, 4, 1024, 256)
    x, g, down, v = args
    route = ids, v, inverse
    routed = make(args, "dual")
    routed.save_tokens = True
    initial = replace(routed.plan, dy_tile="64x64x128_stripe64", half_panel=c == 2048)
    final = replace(initial, adjoint="paired_wide")

    def weight(r, k):
        w = torch.randn((r, k), device=x.device) * 0.02
        return w.bfloat16().requires_grad_()

    shared = Pair(weight(512, 1024), weight(1024, 256), "dense_eden", 128)
    shared.data = shared.pack(*(p.detach() for p in shared.edges))
    plan = replace(SHARED_SCHEDULE, down_dw_tile="64x64", gu_dw_tile="64x64")
    dual = _Dual128Plan(**{k: getattr(plan, k) for k in _DENSE_FIELDS}, rht128_threads=threads)
    joined = Shared(routed, Dense(shared, plan))

    def expert(p):
        return capture(lambda: routed._routed(x, p, route), args, dy)

    def dense(p):
        return capture(lambda: shared._dense(x, p, None), (x, *shared.edges), dy.bfloat16())

    def both(p, q, n):
        return capture(lambda: joined.run(x, (p, q, n), route), (*args, *shared.edges), dy.bfloat16())

    return {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "capacity": c,
        "warps": warps,
        "threads": threads,
        "routed": compare(expert(initial), expert(final)),
        "shared": compare(dense(plan), dense(dual)),
        "both": compare(both(initial, plan, 0), both(final, dual, warps)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--capacity", type=int, default=2048, choices=(512, 1024, 2048))
    p.add_argument("--warps", type=int, default=4, choices=(0, 2, 4, 8))
    p.add_argument("--threads", type=int, default=256, choices=(256, 512))
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(a.capacity, a.warps, a.threads)
    a.output.write_text(json.dumps(data, indent=2))
