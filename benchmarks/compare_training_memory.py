"""Counterbalanced confirmation of two warmed training policies on a single model."""

import argparse
import json
import sys
from pathlib import Path

import torch
from paired_bench import measure

from benchmarks.packed_training_memory import (
    OPTIONS,
    Stack,
    geometry,
    observe,
    synthetic,
)
from benchmarks.train_packed_imagenette import optimizer
from benchmarks.train_packed_stack import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("vit", "lm"))
    p.add_argument("tokens", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", choices=OPTIONS, default="recompute")
    p.add_argument("--candidate", choices=OPTIONS, default="selective_o")
    p.add_argument("--gap", type=float, default=4.0)
    args = p.parse_args()
    geom = geometry(args.task, args.tokens)
    torch.manual_seed(923)
    reuse = next((m for m in (args.reference, args.candidate) if m in ("reuse", "reuse_o")), None)
    model = Stack(geom, reuse)
    initial = sha(model.parameters())
    model.cuda()
    params = list(model.parameters())
    opt = optimizer(model, torch.zeros((), device="cuda"))
    batch = synthetic(geom)
    last = {}

    def step(mode):
        loss, _ = model(batch, mode)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        last[mode] = (loss.detach(), grad)

    def prepare(arm):
        for state in opt.state.values():
            for value in state.values():
                value.zero_()

    for mode in (args.reference, args.candidate):
        step(mode)
        step(mode)
    torch.cuda.synchronize()
    count = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    result = measure(
        lambda: step(args.reference),
        lambda: step(args.candidate),
        gap=args.gap,
        repeats=1,
        prepare=prepare,
        warmup=2,
        observe=observe,
        metadata={
            "command": sys.argv,
            "init": initial,
            "geometry": geom._asdict(),
            "batch": sha(x.float() for x in batch if x is not None),
            "reference": args.reference,
            "candidate": args.candidate,
        },
    )
    if count != torch._dynamo.utils.counters["stats"]["unique_graphs"] or sha(params) != initial:
        raise RuntimeError("model weights or compiled graphs changed")
    result["loss_grad"] = {m: [float(t) for t in pair] for m, pair in last.items()}
    args.output.write_text(json.dumps(result, allow_nan=False))
    print(result["summary"])


if __name__ == "__main__":
    main()
