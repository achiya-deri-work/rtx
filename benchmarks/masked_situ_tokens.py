"""Matched D512 interleaved training with shorter dW rotations and fixed NVFP4 blocks."""

import argparse
import gc
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import masked_situ_angle as study
from . import situ_token_rotation as rot
from . import trace_out_operands as source

train = study.train
timing = study.timing
KEYS = ("mx", "16", "8", "4", "2", "1")


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                rot.__file__,
                source.__file__,
                timing.__file__,
                train.__file__,
                study.streams.inline.__file__,
            ),
        )
    }


def capture(a, key, ids):
    rules = study.streams.Rules("nn")
    torch.compiler.reset()
    with (
        config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False),
        rot.use(int(key)) if key != "mx" else nullcontext({}) as counts,
    ):
        arm = train.DecoderArm(
            a, "mx" if key == "mx" else "publish", ids, model_factory=train.build
        )
    assert arm.replay.graph is not None
    if key != "mx":
        assert (
            rules.round.counts["situ"] == 6 and rules.round.counts["projections"] == 12
        )
        assert counts == dict.fromkeys(("dy", "gate", "x", "z"), 54), counts
    return arm, dict(counts)


def run(opt, seed):
    control = study.archive.load_pair(study.archive.DEFAULT, opt, seed)["nn"][1]
    assert control["device"] == str(
        torch.cuda.get_device_properties(0).uuid
    ) and control["torch"] == str(torch.__version__)
    a = source.config(opt, seed)
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    ids, _ = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = source.tail.additional_holdout(a)
    assert (
        window == control["extra"]
        and train.job.digest([held]) == control["validation"]
        and train.job.digest(ids[: a.steps].split(64)) == control["data"]
    )
    counts = {}
    final = {}

    def create(key):
        arm, counts[key] = capture(a, key, ids)
        assert arm.init == control["init"]
        if key != "mx":
            assert arm.history[0][:2] == control["history"]["B"][0][:2]
        return arm

    def check(arms):
        step = arms["16"].cursor
        for k, arm in arms.items():
            train.verify(arm, opt)
            if k != "mx":
                assert torch.equal(arm.rng, arms["16"].rng)
        scores = {k: arm.check(held) for k, arm in arms.items()}
        index = (step - 12) // 93
        for k, r in (("mx", "A"), ("16", "B")):
            assert arms[k].history == control["history"][r][:step], (k, step)
            assert scores[k] == control["records"][index]["native"][r]
        if step == 1500:
            for arm in arms.values():
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
            native = {k: arm.check(extra) for k, arm in arms.items()}
            common = {"mx": native["mx"]}
            for k in KEYS[1:]:
                common[k] = train.common_readout(arms["mx"], arms[k], extra, native)[
                    "publish"
                ]
                assert native[k] == arms[k].check(extra)
            final.update(
                native=native,
                common=common,
                rng=sha256(arms["16"].rng.numpy()).hexdigest(),
            )
            print(
                "extra",
                opt,
                seed,
                {k: round(v[0], 6) for k, v in native.items()},
                flush=True,
            )
        return scores

    with patch.object(timing, "REPEATS", 93):
        record = timing.interleave(
            KEYS, (seed + train.OPTS.index(opt)) % 2, create, check
        )
    record.update(
        final=final,
        counts=counts,
        source=sources(),
        **{
            k: control[k]
            for k in (
                "seed",
                "opt",
                "init",
                "data",
                "device",
                "torch",
                "validation",
                "archive",
                "extra",
            )
        },
    )
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.out / f"tokens_{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            record = run(args.opt, seed)
            with path.open("x") as f:
                json.dump(record, f, allow_nan=False)
            gc.collect()


if __name__ == "__main__":
    main()
