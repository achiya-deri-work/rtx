"""Bidirectional precision crossovers with the entire optimizer carried across."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import train_masked_dense as train
from .e32_masked import corrupt
from .report_masked_dense import ROOT, verify

TAILS = (372, 93, 12)
ROLES = {"A": "mx", "B": "publish"}


def additional_holdout(a):
    raw = np.load(train.DATA, mmap_mode="r")
    tokens = a.seq * a.batch
    stop = len(raw) - 16 * tokens
    start = stop - 128 * tokens
    assert start >= a.steps * tokens
    extra = raw[start:stop].reshape(128, a.batch, a.seq)
    ids = corrupt(extra, 19874)
    return torch.from_numpy(ids).cuda(), {
        "start": start,
        "stop": stop,
        "seed": 19874,
        "bytes": sha256(extra).hexdigest(),
        "inputs": sha256(ids).hexdigest(),
        "targets": 128 * a.batch * 77,
    }


def names(arm):
    named = dict(arm.model.named_parameters())
    order = {id(p): k for k, p in named.items()}
    assert not arm.opt.banks
    return (
        [order[id(p)] for p in arm.opt.params],
        [(order[id(p)], rows) for p, _, _, rows in arm.opt.embedded],
        [order[id(p)] for p, _ in arm.opt.ordinary],
    )


@torch.no_grad()
def copy_state(arm, src):
    for dst, value in zip(arm.opt.state(), src, strict=True):
        assert value.shape == dst.shape and value.dtype == dst.dtype
        dst.copy_(value)
    train.job.equal(arm.opt.state(), src)


def read(arm, held, extra):
    out = {"held": arm.check(held), "extra": arm.check(extra)}
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    assert torch.isfinite(torch.tensor(list(out.values()))).all()
    return out


def end_scores(arms, held, extra):
    # Score each final model in both precision graphs, including the reverse
    # readout of MXFP8-trained parameters through NVFP4.
    stored = {
        k: [p.detach().clone() for p in arm.model.parameters()]
        for k, arm in arms.items()
    }
    out = {}
    for k, arm in arms.items():
        train.verify(arm, "muon" if arm.opt.muon else "adamw")
        assert arm.cursor == 1500
        assert torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        out[k] = {k: read(arm, held, extra)}
    for evaluator, arm in arms.items():
        other = "A" if evaluator == "B" else "B"
        for key in (other, evaluator):
            with torch.no_grad():
                for p, v in zip(arm.model.parameters(), stored[key], strict=True):
                    p.copy_(v)
            score = read(arm, held, extra)
            if key == other:
                out[other][evaluator] = score
            else:
                assert out[evaluator][evaluator] == score
    return out


def run(width, opt, seed, *, early=False):
    folder = ROOT / f"d{width}"
    plans = (folder / "plans.json").read_bytes()
    raw = (folder / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(raw)
    verify(ref, opt, seed, width=width, screen=sha256(plans).hexdigest())
    assert ref["torch"] == str(torch.__version__)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads(plans),
        group_dense_muon=opt == "muon",
    )
    ids, task = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = additional_holdout(a)
    assert task == ref["task"] and train.job.digest([held]) == ref["validation"]
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    arms = {
        k: train.DecoderArm(a, ROLES[k], ids, model_factory=train.build)
        for k in ref["setup"]
    }
    assert names(arms["A"]) == names(arms["B"])
    for k, arm in arms.items():
        assert arm.init == ref["init"] and arm.check(held) == ref["start_scores"][k]
        train.verify(arm, opt)
    forked = {}
    controls = {k: [] for k in arms}
    tails = tuple(a.steps - n for n in reversed(TAILS)) if early else TAILS
    for tail in (*tails, 0):
        cut = a.steps - tail
        for k, arm in arms.items():
            # Recover all original validation checkpoints, including those
            # between the early and late forks.
            while arm.cursor < cut:
                n = min(cut - arm.cursor, 93 - (arm.cursor - 12) % 93)
                arm.advance(n)
                assert arm.history == ref["history"][k][: arm.cursor], (k, arm.cursor)
                if (arm.cursor - 12) % 93 == 0:
                    check = arm.check(held)
                    assert check == next(
                        row["native"]
                        for row in ref["rows"]
                        if row["step"] == arm.cursor and row["arm"] == k
                    )
                    controls[k].append([arm.cursor, check])
        if not tail:
            break
        for k, arm in arms.items():
            assert (
                arm.cursor == arm.replay.count == cut
                and arm.history == ref["history"][k][:cut]
            )
        print("verified prefix", opt, seed, cut, flush=True)
        saved = {
            k: (
                [p.detach().clone() for p in arm.opt.state()],
                arm.rng.clone(),
                arm.history.copy(),
            )
            for k, arm in arms.items()
        }
        # Keep each destination graph's random stream at the same absolute
        # update index as its uninterrupted control. MX uses no NVFP4 draws.
        for k, arm in arms.items():
            other = "A" if k == "B" else "B"
            copy_state(arm, saved[other][0])
            arm.history = saved[other][2].copy()
            if early:
                while arm.cursor < a.steps:
                    arm.advance(min(93, a.steps - arm.cursor))
            else:
                arm.advance(tail)
        scores = end_scores(arms, held, extra)
        print("tail", tail, {k: v[k]["extra"] for k, v in scores.items()}, flush=True)
        forked[tail] = {
            k: {
                "scores": scores[k],
                "history": arm.history[cut:],
                "rng": sha256(arm.rng.numpy()).hexdigest(),
            }
            for k, arm in arms.items()
        }
        for k, arm in arms.items():
            states, arm.rng, arm.history = saved[k]
            arm.replay.count = arm.cursor = cut
            copy_state(arm, states)
            train.verify(arm, opt)
        del saved, states
    final = end_scores(arms, held, extra)
    assert final["B"]["A"]["held"] == next(
        r["common"] for r in ref["rows"] if r["step"] == 1500 and r["arm"] == "B"
    )
    for k, arm in arms.items():
        assert len(controls[k]) == 16
        assert all(
            row[k]["rng"] == sha256(arm.rng.numpy()).hexdigest()
            for row in forked.values()
        )
    print(
        "controls", opt, seed, {k: v[k]["extra"] for k, v in final.items()}, flush=True
    )
    return {
        "width": width,
        "opt": opt,
        "seed": seed,
        "archive": sha256(raw).hexdigest(),
        "device": ref["device"],
        "torch": ref["torch"],
        "init": ref["init"],
        "data": ref["data"],
        "validation": ref["validation"],
        "extra": window,
        "controls": controls,
        "final": final,
        "tails": forked,
        "group_dense_muon": a.group_dense_muon,
        "roles": ROLES,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(512, 1024))
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS
    )
    p.add_argument(
        "--early", action="store_true", help="Swap states after 12, 93 and 372 updates"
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
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"d{args.width}{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            record = run(args.width, args.opt, seed, early=args.early)
            with path.open("x") as f:
                json.dump(record, f, allow_nan=False)
            print("saved", path, flush=True)
            gc.collect()
