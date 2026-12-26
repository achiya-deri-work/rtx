"""Matched E128 training with two-direction selection inside the QKV and O packers."""

import argparse
import gc
import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_masked_updates as timing
from . import d512_rotary as rotary
from . import report_masked_e128 as audit
from . import situ_angle as angle
from . import situ_projection_rng as projection
from . import train_masked_e128 as train
from .masked_precision_tail import additional_holdout

KEYS = ("mx", "nv", "dy")


@dataclass(frozen=True)
class PairPack(angle.Angle, rotary.Pack):
    grid: tuple = (6.0, 4.0)


@contextmanager
def pair():
    calls = Counter()

    def qkv(*args, **kwargs):
        op = PairPack(*args, **kwargs)
        assert op.heads == 12 and not op.rotated and op.partials
        calls["qkv"] += 1
        return op

    def out(partials, rotated):
        assert partials and not rotated
        calls["out"] += 1
        return angle.Dual(partials, rotated, grid=(6.0, 4.0))

    with (
        patch.object(rotary, "Pack", qkv),
        patch.object(projection, "DualGradient", out),
    ):
        yield calls


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                timing.__file__,
                train.__file__,
                angle.__file__,
                projection.__file__,
                rotary.__file__,
            ),
        )
    }


def run(opt, seed):
    path = audit.ROOT / f"{opt}{seed}.json"
    ref = json.loads(path.read_bytes())
    audit.verify(ref, opt, seed)
    a = train.configure(opt, seed, 93)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__) and ref[
        "screen"
    ] == train.control.signature(train.control.REFERENCE)
    ids, task = train.batches(train.audit.TOKENS, a)
    held = ids[a.steps :]
    extra, window = additional_holdout(a)
    assert ref["task"] == task and ref["validation"] == train.job.digest([held])
    assert ref["data"] == train.job.digest(ids[: a.steps].split(64))
    reverse = bool((seed + train.OPTS.index(opt)) % 2)
    calls = {}
    final = {}
    checkpoints = {}
    for k, label in (("mx", "A"), ("nv", "B")):
        checkpoints[k] = {
            r["step"]: r["native"] for r in ref["rows"] if r["arm"] == label
        }
        checkpoints[k][12] = ref["start_scores"][label]

    def create(k):
        if k == "dy":
            with pair() as seen:
                arm = train.packed.create(a, ids, "grouped")
            calls.update(seen)
            print("specialized", calls, flush=True)
            assert seen["qkv"] == seen["out"] > 0
        elif k == "nv":
            arm = train.packed.create(a, ids, "grouped")
        else:
            arm = train.job.Arm(a, "mx", ids)
        train.verify_model(arm, k != "mx")
        assert arm.init == ref["init"] and arm.replay.graph is not None
        assert (arm.opt.dense_plan is not None) == (opt == "muon")
        assert isinstance(arm.opt, train.packed.grouped.Update) == (k != "mx")
        train.audit.check(arm)
        return arm

    def check(arms):
        mx, nv, dy = (arms[k] for k in KEYS)
        assert torch.equal(dy.rng, nv.rng)
        assert (
            dy.history[0][:2] == nv.history[0][:2]
            and dy.history[0][2] != nv.history[0][2]
        )
        step = nv.cursor
        scores = {}
        for k, arm in arms.items():
            torch.cuda.set_rng_state(arm.rng)
            train.audit.check(arm)
            scores[k] = train.audit.measure(arm.fn, held)
            if k in checkpoints:
                assert (
                    arm.history == ref["history"]["A" if k == "mx" else "B"][:step]
                ), (k, step)
                assert scores[k] == checkpoints[k][step], (k, step, scores[k])
        if step == a.steps:
            native = {k: train.audit.measure(arm.fn, extra) for k, arm in arms.items()}
            for k, arm in arms.items():
                state = (
                    arm.opt.state()
                    if k == "mx"
                    else train.packed.test.state.named(arm).values()
                )
                assert all(torch.isfinite(t).all() for t in state)
                common = (
                    native[k]
                    if k == "mx"
                    else train.common(arm, mx, extra, native["mx"])
                )
                assert train.audit.measure(arm.fn, extra) == native[k]
                final[k] = {
                    "native": native[k],
                    "common": common,
                    "rng": sha256(arm.rng.numpy()).hexdigest(),
                    "repairs": [] if k == "mx" else arm.opt.repaired,
                }
            assert train.common(nv, mx, held, scores["mx"]) == next(
                r["common"]
                for r in ref["rows"]
                if r["arm"] == "B" and r["step"] == step
            )
        return scores

    with train.packed.test.setup(opt) as rewrite, patch.object(timing, "REPEATS", 93):
        doc = timing.interleave(KEYS, reverse, create, check)
        counts = dict(rewrite.counts)
    doc.update(
        opt=opt,
        seed=seed,
        extra=window,
        final=final,
        calls=calls,
        counts=counts,
        reverse=reverse,
        meta={
            k: ref[k]
            for k in (
                "init",
                "data",
                "validation",
                "task",
                "device",
                "torch",
                "screen",
                "params",
            )
        },
        archive=sha256(path.read_bytes()).hexdigest(),
        sources=sources(),
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", nargs="+", type=int, default=train.SEEDS, choices=train.SEEDS
    )
    args = p.parse_args()
    train.control.settings()
    args.out.mkdir(exist_ok=True, parents=True)
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.opt, seed)
            train.control.write(path, result)
            print("saved", path, result["final"], flush=True)
            gc.collect()
