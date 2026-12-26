"""Exercise four-pool assignment inside the existing concurrent E32 schedule."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_parallel_qb as parallel

from . import e32_route_overlap as overlap
from .pool_learning import train

job = overlap.study.job


def run(board, fmt, *, long_run=False):
    original = job.base.timing.interleave
    setup = job.study.setup
    calls = {"setup": 0, "validation": 0}
    control = fmt + "_side_count"
    candidate = fmt + "_pools_side_count"
    validating = False

    def prepare(*params):
        nonlocal held, args, task
        a, ids, *rest = setup(*params)
        if long_run:
            from .train_masked_e128 import audit, batches

            prefix, previous = ids[: a.steps], ids[a.steps :]
            a.steps = 3000
            ids, task = batches(audit.TOKENS, a)
            assert torch.equal(ids[: len(prefix)], prefix) and torch.equal(
                ids[a.steps :], previous
            )
        args = a
        held = ids[a.steps :]
        return a, ids, *rest

    def schedule(scores, ids, k, qb, rounds, packed, owner, *args):
        assert scores.shape == (8192, 32) and (k, qb, rounds) == (4, 5, 64)
        calls["validation" if validating else "setup"] += 1
        parallel._into(scores, ids, owner)

    def experiment(keys, reverse, create, validate):
        def init(k):
            if k == control:
                return create(k)
            with patch.object(overlap.hard, "hard_schedule_into", schedule):
                arm = create(k)
            assert calls["setup"] >= 6
            return arm

        def check(arms, validation=None):
            nonlocal validating
            if validation is None and arms[control].cursor <= 1500:
                scores = validate({control: arms[control]})
            else:
                scores = {
                    control: arms[control].check(
                        held if validation is None else validation
                    )
                }
            assert torch.equal(arms[control].rng, arms[candidate].rng)
            validating = True
            before = calls["validation"]
            with patch.object(overlap.hard, "hard_schedule_into", schedule):
                scores[candidate] = arms[candidate].check(
                    held if validation is None else validation
                )
            assert calls["validation"] >= before + 6
            validating = False
            return scores

        if long_run:
            return train(args, task, keys, reverse, init, check)
        return original(keys, reverse, init, check)

    held = args = task = None
    with (
        patch.object(job.study, "setup", prepare),
        patch.object(job.base.timing, "interleave", experiment),
    ):
        result = overlap.run(board, False, [control, candidate], [512, 2])
    return dict(
        result,
        calls=calls,
        device=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("format", choices=("nv", "mx"))
    p.add_argument("--long-run", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose fresh output")
    job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(args.board, args.format, long_run=args.long_run)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
