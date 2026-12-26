"""Replay matched gradients or measure full-step and isolated SiTU cost."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import compare_down_source as screen
from . import compare_down_updates as timing
from . import masked_token_balance as exp
from . import report_partner_source as report

train = exp.train
src = exp.src


def build(a, key):
    # The shared replay also requests a BF16 weight control (wx). Its
    # comparison applies only to the older "full" arm. Reuse nn here.
    if a.grad == "wx":
        a = SimpleNamespace(**{**vars(a), "grad": "nn"})
    return exp.build(a, key)


def hashes():
    return {
        **exp.hashes(),
        Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def direct(reverse):
    plan = (exp.split.phase.ROOT / "d512" / "plans.json").read_bytes()
    cfg = json.loads(plan)["situ"]
    schedule = src.eden.SiTUSchedule(**cfg["nv"])
    args, _, _, dy = screen.bench.inputs(screen.shape)
    fns = {
        "mx": lambda *a: screen.bench.saved_situ(*a, **cfg["mx"]),
        "balanced": lambda *a: src.situ(*a, schedule, "balanced"),
        "nn": lambda *a: src.situ(*a, schedule, "nn"),
    }
    labels = ["balanced", "mx"] if reverse else ["mx", "balanced"]
    graphs = {key: screen.capture(fns[key], args, dy) for key in (*labels, "nn")}
    checks = []
    for seed in train.SEEDS:
        with torch.no_grad():
            torch.cuda.manual_seed(seed)
            args[0].normal_()
            dy.normal_(std=0.01)
        for f, b, y, g in graphs.values():
            torch.cuda.manual_seed(seed + 10)
            f.replay()
            b.replay()
            assert all(v.isfinite().all() for v in (y, *g))
        _, _, y0, g0 = graphs["nn"]
        _, _, y, g = graphs["balanced"]
        assert (
            torch.equal(y, y0) and torch.equal(g0[0], g[0]) and torch.equal(g0[1], g[1])
        )
        assert not torch.equal(g0[2], g[2])
        checks.append([seed, float(y.detach().float().norm())])
    del graphs["nn"]
    record = screen.bench.measure(graphs, labels, replays=16)
    record.update(
        labels=labels,
        checks=checks,
        device=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),
        plan=sha256(plan).hexdigest(),
        source={
            **hashes(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(
                    Path,
                    (
                        screen.__file__,
                        screen.bench.measure.__code__.co_filename,
                        screen.capture.__code__.co_filename,
                    ),
                )
            },
        },
    )
    return record


def ratios(record):
    assert record["replays_per_sample"] == 16
    labels = record["labels"]
    assert sorted(labels) == ["balanced", "mx"]
    assert (
        tuple(
            "".join("AB"[labels.index(r[0])] for r in group)
            for group in record["groups"]
        )
        == screen.ORDERS
    )
    return {
        part: [
            median(t[i] for t in group if t[0] == "mx")
            / median(t[i] for t in group if t[0] == "balanced")
            for group in record["groups"]
        ]
        for i, part in enumerate(("fwd", "bwd", "total"), 1)
    }


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--jobs",
        nargs="+",
        default=["replay", "direct", "updates"],
        choices=["replay", "direct", "updates"],
    )
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=128),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(exp.parent, "source", src),
        patch.object(exp.study, "src", src),
        patch.object(exp.study, "parent", SimpleNamespace(build=build)),
        patch.object(exp.study, "hashes", hashes),
        patch.object(report, "DOWN_MODES", src.MODES),
        patch.object(report, "DOWN_STUDY", tuple(exp.hashes())),
        patch.object(timing, "OPTIONS", ("mx", "nn", "balanced", "early")),
    ):
        for job in args.jobs:
            if job == "replay":
                for seed in train.SEEDS:
                    exp.study.replay(args.opt, seed, args.root)
                    gc.collect()
            elif job == "direct":
                data = direct(args.opt == "muon")
                print(ratios(data), flush=True)
                save(args.root / f"direct_{args.opt}.json", data)
            else:
                save(
                    args.root / f"updates_{args.opt}.json",
                    timing.run(args.opt, args.root),
                )
