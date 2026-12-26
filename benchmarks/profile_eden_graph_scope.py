"""Charge CUDA Graph RNG setup once across independent layer calls.

Every invocation has separate inputs and weights. Keep the same schedule
and compiler decisions while varying the number of layers per replay.
"""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median

import torch

from rtx.fp8 import MXFP8Problem

from .compare_eden_rng import CASES
from .compare_situ_mx import candidate, inputs, measure, oracle, speed
from .profile_eden_projection import trace
from .tune_eden_projection import plan


def make(kind, n, idx, count):
    if kind == "projection":
        shape = (4096, 512, n)
        problem = MXFP8Problem(shape[0], n, shape[1])
        fn = {
            arm: plan(arm, i, problem, peaks=True)
            for arm, i in [("mx", 1), ("nv", idx)]
        }

        def data():
            x = torch.randn((4096, 512), device="cuda").bfloat16().requires_grad_()
            w = (
                torch.randn((n, 512), device="cuda")
                .mul_(0.02)
                .bfloat16()
                .requires_grad_()
            )
            dy = torch.randn((4096, n), device="cuda").mul_(0.01).bfloat16()
            return (
                (x, w),
                dy,
                (
                    x.float() @ w.float().T,
                    dy.float() @ w.float(),
                    dy.float().T @ x.float(),
                ),
            )
    else:
        row = next(
            r
            for r in json.loads(Path("docs/nvfp4_goal/densewide.json").read_text())
            if r["shape"][0] == 4096
        )
        shape = tuple(row["shape"])
        tile = ("128x64", "64x64", "128x128").index(
            row["arms"]["mx"]["config"]["gate_tile"]
        )
        fn = {
            arm: candidate(
                "dense",
                arm,
                row["arms"]["nv"]["config"],
                i,
                None,
                None,
                rotation_size=16,
            )
            for arm, i in [("mx", tile), ("nv", 0)]
        }

        def data():
            args, _, _, dy = inputs(shape)
            return args, dy, oracle(args, None, None, dy)

    torch.manual_seed(713)
    args, dy, ref = data()
    records = [(args, dy)]
    for _ in range(count - 1):
        other = [
            torch.randn_like(a).mul_(1 if i == 0 else 0.02).requires_grad_()
            for i, a in enumerate(args)
        ]
        records.append((other, torch.randn_like(dy) * 0.01))
    return fn, shape, records, ref


def capture_group(fn, records):
    f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    with torch.cuda.graph(f, stream=stream):
        ys = [fn(*args) for args, _ in records]
    with torch.cuda.graph(b, stream=stream):
        gs = [
            torch.autograd.grad(y, args, dy)
            for y, (args, dy) in zip(ys, records, strict=True)
        ]
    return f, b, ys, gs


def validate(graph, arm, ref):
    f, b, ys, gs = graph
    torch.manual_seed(718)
    before = torch.cuda.get_rng_state()
    f.replay()
    if not torch.equal(before, torch.cuda.get_rng_state()):
        raise ValueError("RNG consumed during forward")
    b.replay()
    after = torch.cuda.get_rng_state()
    if torch.equal(before, after) != (arm == "mx"):
        raise ValueError("Wrong RNG advance")
    errors = []
    for a, r in zip((ys[0], *gs[0]), ref, strict=True):
        err = float((a.float() - r).norm() / r.norm())
        if not err < 0.5:
            raise ValueError(err)
        errors.append(err)
    if not all(t.isfinite().all() for t in [*ys, *(u for g in gs for u in g)]):
        raise ValueError("Non-finite output")
    if arm == "nv":
        saved = [[u.clone() for u in g] for g in gs]
        f.replay()
        b.replay()
        if any(
            a.equal(t)
            for g, v in zip(gs, saved, strict=True)
            for a, t in zip(g, v, strict=True)
        ):
            raise ValueError("Frozen gradients")
        torch.cuda.set_rng_state(before)
        f.replay()
        b.replay()
        for g, v in zip(gs, saved, strict=True):
            for a, t in zip(g, v, strict=True):
                torch.testing.assert_close(a, t, rtol=0, atol=0)
    return errors


def compare(kind, n, idx, count):
    configs, shape, records, ref = make(kind, n, idx, count)
    compiled = {}
    for name, (op, _) in configs.items():
        fn = compiled[name] = torch.compile(
            op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for _ in range(3):
            args, dy = records[0]
            torch.autograd.grad(fn(*args), args, dy)
    result = {
        "kind": kind,
        "shape": shape,
        "plans": {k: v[1] for k, v in configs.items()},
        "scopes": [],
    }
    for num in (1, count):
        graphs = {
            name: capture_group(fn, records[:num]) for name, fn in compiled.items()
        }
        err = {name: validate(g, name, ref) for name, g in graphs.items()}
        pair = measure(graphs, ("mx", "nv"), 12)
        ratios, sp = speed(pair["groups"])
        us = {k: [t * 1e3 / num for t in v] for k, v in pair["ms"].items()}
        nodes = trace(graphs["nv"])
        starts = [v[2] for v in nodes if "DualGradient" in v[0]]
        print(shape, num, us, sp, starts, flush=True)
        result["scopes"].append(
            {
                "calls": num,
                "ratios": ratios,
                "speedup": sp,
                "rel_l2": err,
                "nodes": nodes,
                "us_per_call": us,
                "median_spacing": median([b - a for a, b in itertools.pairwise(starts)])
                if len(starts) > 1
                else None,
                **pair,
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=6)
    a = p.parse_args()
    if a.out.exists() or a.count < 2:
        raise ValueError("Expected a fresh file and at least two calls")
    doc = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind, n, idx in [
            *(("projection", n, i) for n, i in CASES),
            ("dense", 0, 0),
        ]:
            torch.compiler.reset()
            doc["rows"].append(compare(kind, n, idx, a.count))
            a.out.write_text(json.dumps(doc, allow_nan=False) + "\n")
