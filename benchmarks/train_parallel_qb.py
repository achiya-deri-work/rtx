"""E128 matched training with independent 16-sample pools and a global control."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_masked_e128 as large
from .compare_masked_updates import interleave
from .parallel_qb import bounded_tie, build, hard, ref
from .report_masked_e128 import ROOT
from .screen_parallel_qb import LATE


class Checked:
    def __init__(self, plan, b):
        self.plan = plan
        self.b = b
        self.stages = plan.stages

    def launch_into(self, scores, out):
        self.plan.launch_into(scores, out)
        torch._assert_async(
            (self.plan.loads == 1024 // self.b).all(), "Local quota failure"
        )
        if self.b > 1:
            out.bitwise_and_(127)


def run(board, fmt, variant, *, long_run=False):
    opt = large.OPTS[board]
    prior = json.loads((ROOT / f"{opt}741.json").read_bytes())
    a = large.configure(opt, 741, 32)
    if long_run:
        a.steps = 3000
    ids, task = large.batches(large.audit.TOKENS, a)
    held = ids[a.steps :]
    assert large.job.digest([held]) == prior["validation"]
    full, _ = large.batches(
        large.audit.TOKENS, large.configure(opt, 741, prior["repeats"])
    )
    assert large.job.digest(full[: prior["steps"]].split(64)) == prior["data"]
    prefix = min(a.steps, prior["steps"])
    assert torch.equal(ids[:prefix], full[:prefix])
    digest = large.job.digest(ids[: a.steps].split(64))
    del full
    assert prior["device"] == str(torch.cuda.get_device_properties(0).uuid)
    calls = {}
    factories = {}

    def create(key):
        nv = key.startswith("nv")
        b = int(key[-1])
        calls[key] = 0

        def factory(x, k, qb, rounds, *args, **kw):
            assert x.shape == (32768, 128) and (k, qb, rounds) == (4, 5, 64), (
                x.shape,
                k,
                qb,
                rounds,
            )
            assert kw.get("stages") is None
            calls[key] += 1
            return Checked(
                build(x, b, **(LATE[variant] if variant and b == 4 else {})), b
            )

        factories[key] = factory
        with patch.object(hard, "HardRoutingPlan", factory):
            arm = (
                large.packed.create(a, ids, "grouped")
                if nv
                else large.job.Arm(a, "mx", ids)
            )
        assert calls[key] >= a.depth, calls
        large.verify_model(arm, nv)
        large.audit.check(arm)
        assert arm.init == prior["init"] and arm.cursor == 12
        return arm

    def check(arms, validation=held):
        scores = {}
        for key, arm in arms.items():
            torch.cuda.set_rng_state(arm.rng)
            large.audit.check(arm)
            with patch.object(hard, "HardRoutingPlan", factories[key]):
                scores[key] = large.audit.measure(arm.fn, validation)
        assert torch.equal(arms[fmt + "1"].rng, arms[fmt + "4"].rng)
        return scores

    keys = [fmt + "1", fmt + "4"]
    with (
        large.packed.test.setup(opt) as rewrite,
        patch.object(ref, "_deterministic_tie_break", bounded_tie),
    ):
        if long_run:
            from .pool_learning import train

            result = train(a, task, keys, bool(board), create, check)
        else:
            result = interleave(keys, bool(board), create, check)
    return {
        **result,
        "opt": opt,
        "seed": 741,
        "variant": variant,
        "recipe": LATE[variant] if variant else {},
        "data": digest,
        "calls": calls,
        "counts": dict(rewrite.counts),
        "device": prior["device"],
        "torch": str(torch.__version__),
        "reverse": bool(board),
        **{k: prior[k] for k in ("init", "validation")},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("format", choices=("nv", "mx"))
    p.add_argument("--variant", choices=tuple(LATE))
    p.add_argument("--long-run", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose fresh output")
    large.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(args.board, args.format, args.variant, long_run=args.long_run)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
