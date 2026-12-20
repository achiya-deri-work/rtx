"""Steady-state timing and checked single-step counter capture for the 303M encoder."""

import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.profile_sparse_moe import load
from benchmarks.sparse_speed import make
from benchmarks.train_moe_convergence import digest
from benchmarks.train_sparse_mlm import (
    IGNORE,
    LENGTH,
    TOKENS,
    examples,
    step_policy,
    windows,
)
from rtx._routing_hard import HardRoutingPlan


def samples(fns, count):
    marks = [
        [torch.cuda.Event(enable_timing=True) for _ in range(len(fns) + 1)]
        for _ in range(count)
    ]
    for row in marks:
        for e in row:
            e.record()
    torch.cuda.synchronize()
    for row in marks:
        row[0].record()
        for fn, e in zip(fns, row[1:], strict=True):
            fn()
            e.record()
    torch.cuda.synchronize()
    return [
        [a.elapsed_time(b) for a, b in itertools.pairwise(row)]
        + [row[0].elapsed_time(row[-1])]
        for row in marks
    ]


def signature(plans, loss):
    h = hashlib.sha256()
    for p in plans:
        assert (p.loads == 512).all()
        digest(h, [p.current.cpu()])
    return {
        "rounds": [int(p.phase) for p in plans],
        "ids": h.hexdigest(),
        "loss": float(loss),
    }


def run(args):
    state, batches = load(args, 8)
    batch = batches[-1]
    plans = []
    original = HardRoutingPlan.launch_into
    target = json.loads(args.reference.read_text())["route"] if args.reference else None

    def launch(plan, scores, out):
        if all(plan is not x for x in plans):
            plans.append(plan)
        if target is None:
            return original(plan, scores, out)
        # Nsight Compute kernel replay cannot reliably run conditional graphs.
        # Only for counter collection, issue the same compiled repair bodies
        # the number of times observed in the normal execution on this batch.
        with torch.no_grad():
            plan.scores.copy_(scores)
            plan.initialize()
            for i in range(
                target["rounds"][next(j for j, x in enumerate(plans) if plan is x)]
            ):
                plan.body(plan.early_op if i < 16 else None)
            out.copy_(plan.current)

    with patch.object(HardRoutingPlan, "launch_into", launch):
        trainer = make(
            state, batch, "compact", "nvfp4", attention="mxfp8", outer_scales="hybrid"
        )
    graph, _, (loss, hit) = next(iter(trainer.graphs.values()))
    update = trainer.update_graph
    assert len(plans) == 8 and float(trainer.lr) == 0
    for _ in range(12):
        graph.replay()
        update.replay()
    torch.cuda.synchronize()
    trainer.outer.check()
    result = {
        "route": signature(plans, loss),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "params": sum(t.numel() for t in trainer.params),
        "target_count": int((batch[1] != IGNORE).sum()),
        "lengths": batch[-1].diff().tolist(),
        "norm": float(trainer.norm),
    }
    if not math.isfinite(result["norm"]) or not math.isfinite(result["route"]["loss"]):
        raise ValueError("nonfinite graph")
    print(result, flush=True)
    if target is not None:
        if target != result["route"]:
            raise ValueError(
                "counter run did not reproduce the timed assignments and loss"
            )
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        update.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        if target != signature(plans, loss):
            raise ValueError("replay changed assignments or loss")
    else:
        result["before"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result["model_update_step_ms"] = samples([graph.replay, update.replay], 100)
        result["memory"] = [
            torch.cuda.memory_allocated(),
            torch.cuda.max_memory_allocated(),
            torch.cuda.max_memory_reserved(),
        ]
        args.output.write_text(json.dumps(result, allow_nan=False))
        cfg = torch.load(
            args.checkpoint, map_location="cpu", mmap=True, weights_only=True
        )["config"]
        data = np.load(args.corpus, mmap_mode="r")
        offsets, _ = windows(data, cfg["steps"], 32, cfg["seed"], tokens=TOKENS)
        h = hashlib.sha256()
        result["windows"] = []
        for step, start in enumerate(offsets[-100:], cfg["steps"] - 99):
            t = time.perf_counter()
            _, rate = step_policy(step, cfg["steps"], cfg["peak_lr"])
            ids, y, pos, cu = examples(
                data[start : start + TOKENS],
                LENGTH,
                mlm=True,
                seed=cfg["seed"] + step,
                rate=rate,
            )
            draw = ids, y, pos, cu[: 1 + TOKENS // LENGTH]
            digest(h, draw)
            n = int((y != IGNORE).sum())
            b = time.perf_counter()
            trainer.lr.fill_(0)
            loss, hit = trainer.replay(draw)
            update.replay()
            values = torch.stack([loss, trainer.norm, hit]).tolist()
            end = time.perf_counter()
            result["windows"].append(
                {
                    "cpu_ms": 1e3 * (b - t),
                    "total_ms": 1e3 * (end - t),
                    "targets": n,
                    "values": values,
                    "rounds": [int(p.phase) for p in plans],
                }
            )
        trainer.outer.check()
        result["after"] = torch.cuda.memory_allocated()
        print(np.percentile(result["model_update_step_ms"], [50, 95, 99], axis=0))
    args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
