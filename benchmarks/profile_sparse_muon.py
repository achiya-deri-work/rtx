"""Numerical and CUDA graph comparisons of the Arm D expert Gram solvers."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import torch

from benchmarks.sparse_muon import direct, matrices, prepare, selected_rows, solve


def observe():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=clocks.sm,clocks.mem,power.draw,memory.used",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def snapshot(checkpoint, rows):
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    batches = []
    for layer in range(8):
        for bank in (1, 2):
            value = state["optimizer"]["state"][layer * 6 + bank]["exp_avg"]
            m = matrices(value.cuda().float(), bank == 2)
            assert m.shape == ((60 if bank == 2 else 120), 256, 768)
            batches.append(prepare(m, selected_rows(m, rows)))
    return batches


def compare(x, y):
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite solver output")
    err = x.float() - y.float()
    rel = err.norm(dim=(1, 2)) / x.float().norm(dim=(1, 2)).clamp_min(1.0e-7)
    q = rel.quantile(torch.tensor([0.5, 0.95, 1.0], device=x.device)).tolist()
    return {"relative_l2_p50_p95_max": q, "max_abs": err.abs().max().item()}


def capture(xs, backend):
    eye = torch.eye(xs[0].shape[1], device="cuda", dtype=torch.float16)

    def one():
        return [solve(x, backend, eye) for x in xs]

    one()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        ys = one()
    graph.replay()
    first = torch.cat(ys)
    for _ in range(4):
        graph.replay()
    if not torch.equal(first, torch.cat(ys)):
        raise ValueError("Non-deterministic graph replay")
    return graph, ys


def main(args):
    from paired_bench import measure

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    report = {}
    for checkpoint in args.checkpoints:
        xs = snapshot(checkpoint, 64)
        x = torch.cat(xs)
        oracle = direct(x)
        errors = {}
        for name in ("torch", "cta", "cluster"):
            errors[name] = compare(oracle, solve(x, name))
            if errors[name]["relative_l2_p50_p95_max"][-1] >= 0.02:
                raise ValueError(errors[name])
        print(checkpoint.name, errors, flush=True)
        report[checkpoint.name] = errors
    for layout, groups in [("banks", xs), ("combined", [x])]:
        paths = {name: capture(groups, name) for name in ("torch", "cta", "cluster")}
        for name, (_, ys) in paths.items():
            if compare(oracle, torch.cat(ys))["relative_l2_p50_p95_max"][-1] >= 0.02:
                raise ValueError(name)

        def prime(_, paths=paths):
            for _ in range(12):
                paths["cta"][0].replay()

        for a, b in [("torch", "cta"), ("cta", "cluster")]:
            record = measure(
                paths[a][0].replay,
                paths[b][0].replay,
                metadata={
                    "A": a,
                    "B": b,
                    "layout": layout,
                    "batch": [len(t) for t in groups],
                    "checkpoint": checkpoint.name,
                    "solver": "FP16 Gram NS5 resets 2 and 4",
                    "GPU": os.environ["CUDA_VISIBLE_DEVICES"],
                },
                prepare=prime,
                observe=observe,
            )
            print(layout, a, b, record["summary"], flush=True)
            report[f"{layout}_{a}_{b}"] = record
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
