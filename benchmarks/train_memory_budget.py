"""Matched training and held-out checks for the packed training memory study."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.packed_training_memory import (
    NUMERIC_PROBES,
    OPTIONS,
    Stack,
    geometry,
    observe,
)
from benchmarks.train_packed_imagenette import optimizer
from benchmarks.train_packed_stack import data, sha


@torch.no_grad()
def evaluate(model, mode, validation):
    totals = torch.zeros(3, device="cuda", dtype=torch.float64)
    for batch, n in validation():
        logits = model(batch, mode)[1][:n]
        labels = batch[-1][:n]
        totals[0] += F.cross_entropy(logits, labels, reduction="sum")
        totals[1] += (logits.argmax(-1) == labels).sum()
        totals[2] += (labels != -100).sum()
    loss, hits, n = totals.tolist()
    return {"loss": loss / n, "acc": hits / n, "n": int(n)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("vit", "lm"))
    parser.add_argument("data", type=Path)
    parser.add_argument("mode", choices=(*OPTIONS, *NUMERIC_PROBES))
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=923)
    parser.add_argument("--snapshot", type=Path, help="Save final weights and optimizer for gradient replay")
    args = parser.parse_args()
    geom = geometry(args.task, 8192 if args.task == "lm" else 16384)
    torch.manual_seed(args.seed)
    train, val, corpus = data(args, geom)
    model = Stack(geom, args.mode)
    params = list(model.parameters())
    report = {
        "command": sys.argv,
        "geometry": geom._asdict(),
        "init": sha(params),
        "corpus": corpus,
        "seed": args.seed,
        "before": observe(),
        "torch": str(torch.__version__),
        "parameters": sum(p.numel() for p in params),
        "steps": [],
    }
    model.cuda()
    lr = torch.zeros((), device="cuda")
    opt = optimizer(model, lr)
    peak = 0.00015 if geom.causal else 0.0002
    digest = hashlib.sha256()
    tick, tock = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    elapsed = 0.0
    for i in range(1, args.steps + 1):
        batch, desc = next(train)
        digest.update(desc)
        rate = peak * min(1, i / 75) * (0.1 + 0.9 * math.cos(math.pi * 0.5 * i / args.steps) ** 2)
        lr.fill_(rate)
        tick.record()
        start = time.monotonic()
        loss, _ = model(batch, args.mode)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tock.record()
        tock.synchronize()
        elapsed += time.monotonic() - start
        row = {
            "step": i,
            "lr": rate,
            "elapsed": elapsed,
            "ms": tick.elapsed_time(tock),
            "loss": loss.item(),
            "grad": norm.item(),
        }
        if not math.isfinite(row["loss"] + row["grad"]):
            raise ArithmeticError("nonfinite update")
        report["steps"].append(row)
        if i in (1, 10, args.steps) or i % 100 == 0:
            row.update(batch=digest.hexdigest(), peak=torch.cuda.max_memory_allocated())
            if i == args.steps or i % 300 == 0:
                row["validation"] = evaluate(model, args.mode, val)
            if i == args.steps:
                report["after"] = observe()
                report["common"] = evaluate(model, "bf16", val) if args.mode != "bf16" else row["validation"]
            print(row)
            args.output.write_text(json.dumps(report, allow_nan=False))
    if args.snapshot:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, args.snapshot)


if __name__ == "__main__":
    main()
