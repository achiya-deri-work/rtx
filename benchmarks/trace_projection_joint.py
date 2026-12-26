"""Separate replay boundary cost from the 4096x512 output projection GPU span."""

import argparse
import json
import time
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from . import check_projection_boundary as boundary
from . import compare_projection_turns as job


def capture(key, args):
    torch.compiler.reset()
    x, w, dy = args
    if key == "mx":
        op, _ = job.registered.plan(
            "mx", 1, job.registered.MXFP8Problem(4096, 512, 512)
        )
    else:
        op = partial(
            job.registered.direct_projection,
            fwd=job.FRONT_PACK.key,
            **job.registered.CONFIG,
        )
    op = torch.compile(
        op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(3):
        torch.autograd.grad(op(x, w), (x, w), dy)
    stream = torch.cuda.current_stream()
    graphs = {}
    for mode in ("split", "joint"):
        f = torch.cuda.CUDAGraph()
        b = torch.cuda.CUDAGraph() if mode == "split" else None
        with torch.cuda.graph(f, stream=stream):
            out = op(x, w)
            if b is None:
                grads = torch.autograd.grad(out, (x, w), dy)
        if b is not None:
            with torch.cuda.graph(b, stream=stream):
                grads = torch.autograd.grad(out, (x, w), dy)
        graphs[mode] = (f, b, [], (out, *grads))
    return graphs


def run(reverse, trace):
    torch.manual_seed(981)

    def draw(n, s, grad=True):
        return (
            torch.randn(n, 512, device="cuda").mul_(s).bfloat16().requires_grad_(grad)
        )

    args = draw(4096, 1), draw(512, 0.02), draw(4096, 0.01, False)
    keys = ("mx", "nv")[:: -1 if reverse else 1]
    arms = {k: capture(k, args) for k in keys}
    for seed in (982, 983):
        boundary.check(arms, args, seed)
    modes = ("marked", "split", "joint")[:: -1 if reverse else 1]
    before = torch.cuda.get_rng_state()
    count = 32
    marks = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
        for _ in range(count)
    ]
    left, right = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )

    def batch(key, mode):
        f, b = arms[key]["joint" if mode == "joint" else "split"][:2]
        torch.cuda.set_rng_state(before)
        left.record()
        for a, m, z in marks:
            if mode == "marked":
                a.record()
            f.replay()
            if mode == "marked":
                m.record()
            if b is not None:
                b.replay()
            if mode == "marked":
                z.record()
        right.record()
        right.synchronize()
        return left.elapsed_time(right) * 1000 / count

    for mode in modes:
        for k in keys:
            batch(k, mode)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    results = []
    if trace:
        torch.cuda.cudart().cudaProfilerStart()
        for mode in modes:
            for k in keys:
                with torch.cuda.nvtx.range(f"{mode}/{k}"):
                    results.append((mode, k, batch(k, mode)))
        torch.cuda.cudart().cudaProfilerStop()
    else:
        for g, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
            if g:
                time.sleep(4)
            for i, letter in enumerate(order):
                k = keys[int(letter == "B")]
                offset = (i + g) % 3
                for mode in modes[offset:] + modes[:offset]:
                    batch(k, mode)
                    results.append((g, mode, k, batch(k, mode)))
    growth = torch.cuda.memory_allocated() - baseline
    peak = torch.cuda.max_memory_allocated()
    boundary.check(arms, args, 984)
    return {
        "trace": trace,
        "reverse": reverse,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "count": count,
        "rows": results,
        "peak": peak,
        "growth": growth,
        "plan": job.FRONT_PACK.key,
        "grad": job.registered.CONFIG,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    boundary.__file__,
                    job.registered.__file__,
                    "rtx/kernels/projection_warp.py",
                    "rtx/kernels/pingpong.py",
                    "rtx/kernels/projection_pipeline.py",
                ),
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.reverse, a.trace)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
