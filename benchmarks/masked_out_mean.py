"""Measure projection gradient mean preservation in complete D512 training."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import compare_masked_updates as timing
from . import report_situ_angle as archive
from . import trace_out_mean as mean

source = mean.source
train = source.train
KEYS = ("mx", "nn", "full", "early")


def run(opt, seed, mode):
    raw = (archive.DEFAULT / f"training_{opt}{seed}.json").read_bytes()
    record = json.loads(raw)
    a = source.config(opt, seed)
    a.mode = mode
    assert record["torch"] == str(torch.__version__)
    assert record["device"] == str(torch.cuda.get_device_properties(0).uuid)
    ids, _ = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = source.tail.additional_holdout(a)
    assert (
        record["extra"] == window and train.job.digest([held]) == record["validation"]
    )
    assert train.job.digest(ids[: a.steps].split(64)) == record["data"]
    scores = {}

    def create(key):
        arm = train.DecoderArm(
            a,
            "mx" if key == "mx" else "publish",
            ids,
            model_factory=mean.build if key == "full" else train.build,
        )
        assert arm.init == record["init"]
        arm.advance(64 - arm.cursor)
        assert arm.cursor == 64 and arm.replay.graph is not None
        ref = record["history"]["mx" if key == "mx" else "nn"]
        assert arm.history[0][:2] == ref[0][:2]
        if key != "full":
            assert arm.history == ref[:64]
        return arm

    def check(arms):
        if arms["nn"].cursor == 64:
            full, early = arms["full"], arms["early"]
            assert source.tail.names(full) == source.tail.names(early)
            assert torch.equal(full.rng, early.rng)
            assert full.history[0][2] != early.history[0][2]
            source.tail.copy_state(early, list(full.opt.state()))
            early.history = full.history.copy()
            assert full.check(held) == early.check(held)
            cut_scores = {k: arm.check(held) for k, arm in arms.items()}
            for arm in arms.values():
                arm.advance(12)
            return cut_scores
        step = arms["nn"].cursor
        for k, arm in arms.items():
            train.verify(arm, opt)
            if k in ("mx", "nn"):
                assert arm.history == record["history"][k][:step]
            if k != "mx":
                assert torch.equal(arm.rng, arms["nn"].rng)
        if step == 1500:
            for arm in arms.values():
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
            native = {k: arm.check(extra) for k, arm in arms.items()}
            common = {"mx": native["mx"]}
            for k in KEYS[1:]:
                common[k] = train.common_readout(arms["mx"], arms[k], extra, native)[
                    "publish"
                ]
                assert arms[k].check(extra) == native[k]
            for k in ("mx", "nn"):
                assert (
                    native[k] == record["final"]["native"][k]
                    and common[k] == record["final"]["common"][k]
                )
            scores.update(
                native=native,
                common=common,
                rng=sha256(arms["nn"].rng.numpy()).hexdigest(),
            )
            assert scores["rng"] == record["final"]["rng"]
            print(opt, seed, native, flush=True)
        return {k: arm.check(held) for k, arm in arms.items()}

    with patch.object(timing, "REPEATS", 89):
        result = timing.interleave(
            KEYS, (seed + train.OPTS.index(opt)) % 2, create, check
        )
    assert scores
    result.update(
        opt=opt,
        seed=seed,
        mode=mode,
        final=scores,
        archive=sha256(raw).hexdigest(),
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path, (__file__, source.__file__, mean.__file__, timing.__file__)
            )
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=mean.GROUP, default="target")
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
    assert not torch.backends.cuda.matmul.allow_tf32
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.out / f"{args.mode}_{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.opt, seed, args.mode)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
            gc.collect()
