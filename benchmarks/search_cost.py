"""Estimate per-trial wall cost using the component factories known before evaluation."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

from .search_learning import EXPERT, MLP, ROUTE, load, write
from .search_ranker import encoded, fit, predict


def decode(family, raw):
    if family == EXPERT:
        from rtx.moe import MXFP8MoEConfig

        return MXFP8MoEConfig.from_dict(raw)
    if family == MLP:
        from rtx.mlp import MLP_CONFIG_REVISION, MXFP8MLPConfig

        return MXFP8MLPConfig.from_dict({"revision": MLP_CONFIG_REVISION, **raw})
    from rtx.routing import RoutingKernelConfig

    return RoutingKernelConfig.from_dict(raw)


def footprint(context, config, seen, *, initial=False):
    from rtx.autotune._compile_jobs import jobs

    required = set(jobs(context, config))
    new = required - seen
    w = context.workload
    x = {
        "family": context.family,
        "sms": context.device["multiprocessor_count"],
        "initial": initial,
        "required": len(required),
        "new": len(new),
        "reuse": len(required) - len(new),
        "saved": w.get("backward_state", "recompute"),
    }
    for k in (
        "m",
        "n",
        "k",
        "h",
        "tokens",
        "experts",
        "hidden",
        "top_k",
        "capacity",
        "d_model",
    ):
        if k in w:
            x[k] = w[k]
    for name, jobs_ in (("new.", new), ("all.", required)):
        x.update(Counter(name + j.symbol for j in jobs_))
    return required, encoded(x)


def train(root, out):
    data = load(root)
    train = []
    valid = defaultdict(list)
    costs = defaultdict(list)
    for s in data:
        f = s["family"]
        if s["fold"] == "test" or f not in (EXPERT, ROUTE, MLP):
            continue
        context = SimpleNamespace(**s["context"])
        seen = set()
        for r in s["rows"]:
            c = decode(f, r["config"])
            required, x = footprint(context, c, seen, initial=r["seq"] == 0)
            seen.update(required)
            seconds = r["elapsed_s"]
            if seconds <= 0:
                raise ValueError("non-positive trial time")
            if s["fold"] == "train":
                train.append({"x": x, "y": math.log(seconds)})
                costs[f].append(seconds)
            else:
                valid[f].append((x, seconds))
    model = fit(train, False)
    write(out / "cost_model.json", model)
    report = {"train": len(train), "validation": {}}
    for f, rows in valid.items():
        base = median(costs[f])
        vals = [(math.exp(predict(model, x)), t) for x, t in rows]
        report["validation"][f] = {
            "n": len(vals),
            "baseline_mae_s": mean(abs(t - base) for _, t in vals),
            "mae_s": mean(abs(p - t) for p, t in vals),
            "median_factor": median(max(p / t, t / p) for p, t in vals),
            "planned_jobs": sum(x["required"] for x, _ in rows),
            "reused": sum(x["reuse"] for x, _ in rows),
        }
    write(out / "cost.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    train(args.root, args.out)
