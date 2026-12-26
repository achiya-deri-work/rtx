"""Compare interleaved eight-block replay with one isolated training graph."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_deep_e128 as deep

job = deep.job


def replay(opt, seed, key, steps):
    a = job.configure(opt, seed, 93)
    a.depth, a.steps = 8, steps
    ids, _ = job.batches(job.audit.TOKENS, a)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    def factory(scores, k, qb, rounds, *args, **kw):
        assert scores.shape == (32768, 128) and (k, qb, rounds) == (4, 5, 64)
        return deep.Checked(deep.build(scores, 4, **deep.POLICY), 4)

    with (
        patch.object(deep.hard, "HardRoutingPlan", factory),
        patch.object(deep.ref, "_deterministic_tie_break", deep.bounded_tie),
        patch.object(deep.BalancedRouter, "log_affinities", deep._shifted_affinity),
        job.packed.test.setup(opt),
    ):
        assert job.job.Replay.pool is None
        arm = (
            job.packed.create(a, ids, "grouped")
            if key == "B"
            else job.job.Arm(a, "mx", ids)
        )
        job.verify_model(arm, key == "B")
        setup_peak = torch.cuda.max_memory_allocated()
        arm.advance(steps - 12)
        train_peak = torch.cuda.max_memory_allocated()
        job.audit.check(arm)
        score = job.audit.measure(arm.fn, ids[steps:])
    return {
        "init": arm.init,
        "seed": seed,
        "opt": opt,
        "arm": key,
        "history": arm.history,
        "steps": steps,
        "score": score,
        "input_bytes": before,
        "setup_peak_bytes": setup_peak,
        "through_train_peak_bytes": train_peak,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("arm", choices=("A", "B"))
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=741)
    p.add_argument("--steps", type=int, choices=(105, 384, 1500), default=384)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    job.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        doc = replay(job.OPTS[args.board], args.seed, args.arm, args.steps)
    print("verified through", args.steps, doc["score"])
    with args.out.open("x") as f:
        json.dump(doc, f, allow_nan=False)
