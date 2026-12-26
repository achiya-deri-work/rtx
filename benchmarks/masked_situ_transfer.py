"""Test locked SiTU gradient packing choices on new seeds and a new holdout."""

import argparse
import gc
import json
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import confirm_dense_pack as packed
from . import masked_situ_joint as study
from .e32_masked import corrupt

rot, train, timing = study.rot, study.train, study.timing
SEEDS = (751, 752, 753)
LOCKED = {"adamw": 1, "muon": 2}
STEPS = 1500


@dataclass(frozen=True)
class Corrected(rot.Token, rot.adj.CorrectedDerivative):
    span: int = 16


@dataclass(frozen=True)
class Guarded(rot.Token, rot.dual.GuardedDualGradient):
    span: int = 16


@contextmanager
def tuned_span(span):
    # The parallel schedule uses corrected SiTU derivatives and guards zero
    # tiles. Projection dY uses the same class without rotation. Leave it alone.
    original = rot.dual.GuardedDualGradient
    with study.select(span) as counts:

        def dual(partials=False, rotated=True):
            if not rotated:
                return original(partials, rotated)
            counts["dy"] += 1
            return Guarded(partials, rotated, span=span)

        def derivative(*args, **kwargs):
            op = Corrected(*args, **kwargs, span=span)
            assert op.rotate_dw and not op.reuse_gate and op.direction == "paired"
            assert op.vpl == op.rotation_size == 16
            counts["gate"] += 1
            return op

        with (
            patch.object(rot.dual, "GuardedDualGradient", dual),
            patch.object(rot.adj, "CorrectedDerivative", derivative),
        ):
            yield counts


def capture(a, key, ids):
    from contextlib import nullcontext

    candidate = key.startswith("n")
    rules = study.streams.Rules("nearest" if candidate else "nn")
    rules.round = packed.DenseScaleRounding(projection_zero_safe=True)
    torch.compiler.reset()
    with (
        config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False),
        tuned_span(LOCKED[a.opt]) if candidate else nullcontext({}) as counts,
    ):
        arm = train.DecoderArm(
            a, "mx" if key == "mx" else "publish", ids, model_factory=train.build
        )
    assert arm.replay.graph is not None
    assert (arm.opt.dense_plan is not None) == a.group_dense_muon
    if key != "mx":
        assert dict(rules.round.counts) == {
            "situ": 6,
            "projections": 12,
            "bytes": 125841408,
        }
    if candidate:
        assert counts == dict.fromkeys(("dy", "gate", "x", "z"), 54), counts
    assert rules.changed == 12 * candidate
    return arm, {
        "span": dict(counts),
        "round": dict(rules.round.counts),
        "changed": rules.changed,
    }


def holdout(a):
    # Middle of the shard, away from both the initial training stream and
    # the two development windows at its end.
    source = np.load(train.DATA, mmap_mode="r")
    size = a.batch * a.seq
    start = (len(source) // (2 * size)) * size
    stop = start + 256 * size
    assert a.steps * size <= start and stop <= len(source) - 144 * size
    raw = source[start:stop].reshape(-1, a.batch, a.seq)
    ids = corrupt(raw, 19875)
    return torch.from_numpy(ids).cuda(), {
        "start": start,
        "stop": stop,
        "seed": 19875,
        "inputs": sha256(ids).hexdigest(),
        "raw": sha256(raw).hexdigest(),
        "targets": 256 * a.batch * 77,
    }


def run(opt, seed):
    a = study.tokens.source.config(opt, seed)
    plan = packed.plan_bytes(512, opt, overlap=True)
    a.plans = json.loads(plan)
    assert a.steps == STEPS and a.batch == 16 and a.seq == 512
    ids, task = train.batches(train.DATA, a)
    held = ids[STEPS:]
    extra, window = holdout(a)
    choice = "n" + str(LOCKED[opt])
    keys = ("mx", "s16", choice)
    arms, counts = {}, {}

    def make(k):
        arms[k], counts[k] = capture(a, k, ids)
        return arms[k]

    def validate(current):
        for arm in current.values():
            train.verify(arm, opt)
            assert study.wide.tail.names(arm) == study.wide.tail.names(current["mx"])
        control, trial = current["s16"], current[choice]
        assert torch.equal(control.rng, trial.rng)
        assert control.history[0][:2] == trial.history[0][:2]
        assert control.history[0][2] != trial.history[0][2]
        return {k: arm.check(held) for k, arm in current.items()}

    reverse = bool((seed + train.OPTS.index(opt)) % 2)
    with patch.object(timing, "REPEATS", 93):
        result = timing.interleave(keys, reverse, make, validate)
    assert all(arm.cursor == STEPS for arm in arms.values())
    mx = arms["mx"]
    final = {}
    for k in keys:
        arm = arms[k]
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        native = arm.check(extra)
        common = (
            native
            if k == "mx"
            else train.common_readout(mx, arm, extra, {"mx": final["mx"]["native"]})[
                "publish"
            ]
        )
        assert arm.check(extra) == native
        final[k] = {
            "native": native,
            "common": common,
            "rng": sha256(arm.rng.numpy()).hexdigest(),
        }
    result.update(
        opt=opt,
        seed=seed,
        init=mx.init,
        extra=window,
        task=task,
        validation=train.job.digest([held]),
        data=train.job.digest(ids[:STEPS].split(64)),
        source={
            **study.sources(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(
                    Path,
                    (
                        __file__,
                        packed.__file__,
                        study.tokens.source.__file__,
                        train.job.__file__,
                        study.rot.adj.__file__,
                    ),
                )
            },
        },
        choice=choice,
        steps=STEPS,
        counts=counts,
        reverse=reverse,
        plans=sha256(plan).hexdigest(),
        device=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),
        final=final,
    )
    print("final", opt, seed, final, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=LOCKED)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.opt, seed)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
            gc.collect()
