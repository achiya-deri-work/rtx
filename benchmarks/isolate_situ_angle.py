"""Separate RHT16 SiTU gradient changes from direct projection gradient changes."""

import argparse
import gc
import json
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import masked_situ_angle as study

train, angle = study.train, study.angle
KEYS = ("nearest", "mlp", "attention", "pair_near")
NEW = KEYS[1:3]


@contextmanager
def select(key):
    if key not in KEYS:
        raise ValueError(key)
    grid = angle.GRIDS["pair"]
    apply_mlp = key in ("mlp", "pair_near")
    apply_attn = key in ("attention", "pair_near")
    original, derivative = angle.dual.DualGradient, angle.adj.Derivative
    counts = Counter()

    def dual(partials=False, rotated=True):
        enabled = apply_mlp if rotated else apply_attn
        counts[("dy" if rotated else "attn") + str(int(enabled))] += 1
        if enabled:
            return angle.Dual(partials, rotated, grid=grid)
        return original(partials, rotated)

    def grad(*args, **kwargs):
        counts["gate" + str(int(apply_mlp))] += 1
        if apply_mlp:
            return angle.Derivative(*args, **kwargs, grid=grid)
        return derivative(*args, **kwargs)

    with (
        patch.object(angle.dual, "DualGradient", dual),
        patch.object(angle.adj, "Derivative", grad),
    ):
        yield counts


def run(root, opt, seed):
    raw = (root / f"training_{opt}{seed}.json").read_bytes()
    record = json.loads(raw)
    assert record["source"] == study.source()
    assert record["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert record["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((study.archive.ROOT / "d512/plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
    )
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    ids, _ = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = study.streams.study.split.phase.tail.additional_holdout(a)
    assert (
        window == record["extra"] and train.job.digest([held]) == record["validation"]
    )
    assert train.job.digest(ids[: a.steps].split(64)) == record["data"]
    mx = train.DecoderArm(a, "mx", ids, model_factory=train.build)
    assert mx.history == record["history"]["mx"][:12]
    counts = {}
    arms = {}

    def create(key):
        with select(key) as count:
            arm = train.DecoderArm(a, "publish", ids, model_factory=train.build)
        assert arm.init == record["init"]
        assert arm.history[0][:2] == record["history"]["nn"][0][:2]
        assert arm.replay.graph is not None
        assert len(count) == 3 and sorted(count.values()) == [54, 54, 108], count
        counts[key] = dict(count)
        arms[key] = arm
        return arm

    def check(current):
        assert len({a.history[0][2] for a in current.values()}) == len(KEYS)
        for k, v in current.items():
            train.verify(v, opt)
            if k not in NEW:
                assert v.history == record["history"][k][: v.cursor]
            assert torch.equal(v.rng, current["nearest"].rng)
        return {k: v.check(held) for k, v in current.items()}

    torch.compiler.reset()
    rules = study.streams.Rules("nearest")
    with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
        result = study.timing.interleave(
            KEYS, (seed + train.OPTS.index(opt)) % 2, create, check
        )
    assert rules.changed >= 12 and rules.changed % 12 == 0
    final = {}
    for k in NEW:
        arm = arms[k]
        assert arm.cursor == 524
        while arm.cursor < a.steps:
            arm.advance(min(93, a.steps - arm.cursor))
        train.verify(arm, opt)
        assert torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        assert sha256(arm.rng.numpy()).hexdigest() == record["final"]["rng"]
        native = arm.check(extra)
        common = train.common_readout(mx, arm, extra, {"mx": mx.check(extra)})[
            "publish"
        ]
        assert arm.check(extra) == native
        final[k] = {"native": native, "common": common, "held": arm.check(held)}
        print("extra", opt, seed, k, final[k], flush=True)
    result.update(
        opt=opt,
        seed=seed,
        final=final,
        counts=counts,
        archive=sha256(raw).hexdigest(),
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.out / f"isolated_{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.out, args.opt, seed)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
            gc.collect()
