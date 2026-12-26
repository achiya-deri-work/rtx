"""Interleave D512 gate/up grid variants with production 4/6 and MXFP8."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import compare_down_updates as full
from . import compare_situ_mx as bench
from . import masked_gate_grid as exp
from . import report_gate_grid as audit
from .compare_situ_backward import capture

train = exp.train
CASES = ("mx", "nn", "gain", "near", "near_gain", "upper")


def build(a, key):
    if a.grad == "nn":
        return train.build(a, key)
    return exp.build(a, key)


def hashes():
    return {
        **exp.hashes(),
        Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def measure(graph):
    f, b, _, _ = graph
    pairs = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(16)
    ]
    for t, u, v in pairs:
        t.record()
        f.replay()
        u.record()
        b.replay()
        v.record()
    pairs[-1][-1].synchronize()
    return [
        sum(p[i].elapsed_time(p[j]) for p in pairs) / len(pairs)
        for i, j in ((0, 1), (1, 2), (0, 2))
    ]


def score(rows, reverse):
    assert len(rows) == 16 * len(CASES)
    for i in range(4):
        assert [r[1] for r in rows if r[0] == i] == full.timing.order(CASES, i, reverse)

    def center(i, k, j):
        return median(r[2][j] for r in rows if r[0] == i and r[1] == k)

    return {
        k: {
            name: [center(i, "mx", j) / center(i, k, j) for i in range(4)]
            for j, name in enumerate(("fwd", "bwd", "total"))
        }
        for k in CASES[1:]
    }


def direct(opt):
    reverse = opt == "muon"
    torch.manual_seed(741)
    plan = (exp.split.phase.ROOT / "d512" / "plans.json").read_bytes()
    cfg = json.loads(plan)["situ"]
    schedule = train.SiTUSchedule(**cfg["nv"])
    args, _, _, dy = bench.inputs((8192, 512, 1280))
    graphs = {}
    for name in CASES[::-1] if reverse else CASES:

        def fn(x, g, w, k=name):
            if k == "mx":
                return train.saved_situ(x, g, w, **cfg["mx"])
            return exp.situ(x, g, w, schedule, "control" if k == "nn" else k)

        graphs[name] = capture(fn, args, dy)
    checks = []
    for seed in train.SEEDS:
        with torch.no_grad():
            torch.cuda.manual_seed(seed)
            args[0].normal_()
            dy.normal_(std=0.01)
        oracle = bench.oracle(args, None, None, dy)
        errors = {}
        for name, (f, b, y, gs) in graphs.items():
            torch.cuda.manual_seed(seed + 10)
            f.replay()
            b.replay()
            assert all(t.isfinite().all() for t in (y, *gs))
            errors[name] = [
                float((t.detach().float() - ref).norm() / ref.norm())
                for t, ref in zip((y, *gs), oracle, strict=True)
            ]
            assert max(errors[name]) < 0.5
        checks.append(errors)
    rows = []
    for g in graphs.values():
        measure(g)
    for i in range(4):
        if i:
            time.sleep(4)
        for k in full.timing.order(CASES, i, reverse):
            rows.append((i, k, measure(graphs[k])))
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "opt": opt,
        "plan": sha256(plan).hexdigest(),
        "checks": checks,
        "rows": rows,
        "ratios": score(rows, reverse),
        "source": {
            **hashes(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(
                    Path,
                    (
                        bench.__file__,
                        capture.__code__.co_filename,
                        full.timing.__file__,
                    ),
                )
            },
        },
    }


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--jobs",
        nargs="+",
        choices=("direct", "updates"),
        default=("direct", "updates"),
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
        patch.object(full.study.parent, "build", build),
        patch.object(full, "OPTIONS", CASES),
        patch.object(full.study, "hashes", hashes),
        patch.object(full.report, "DOWN_MODES", exp.MODES),
        patch.object(full.report, "training", audit.training),
        patch.object(full.report, "DOWN_STUDY", tuple(exp.hashes())),
    ):
        if "direct" in args.jobs:
            record = direct(args.opt)
            write(args.root / f"direct_{args.opt}.json", record)
            for key, d in record["ratios"].items():
                print(key, *map(median, d.values()), flush=True)
        if "updates" in args.jobs:
            write(args.root / f"updates_{args.opt}.json", full.run(args.opt, args.root))
