"""Audit the E36 six-cell design before attributing projection and SiTU gaps."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .eden_banks import paired
from .eden_banks_cross import COMBINATIONS, SOURCE, STEPS, dest, validate
from .eden_matrix import OPTIMIZERS, SEEDS
from .report_eden_banks import audit, contrast, limits, metrics
from .report_eden_duration import METRICS, quality
from .report_eden_factorial import contrasts
from .report_eden_matrix import write
from .run_eden_matrix import margins

SCALES = ("dynamic", "constant")
ARMS = ("mx", "projection", "situ_dynamic", "situ_constant", *SCALES)


def load(base, root):
    runs = audit(base, STEPS, SOURCE)
    for opt in OPTIMIZERS:
        for seed in SEEDS:
            for case in COMBINATIONS:
                row = json.loads(dest(root, opt, case, seed).read_text())
                runs[opt, case, seed] = validate(row, runs, opt, case, seed)
    paired(list(runs.values()))
    return runs


def factorial(runs, opt, seed, scale):
    arms = {
        "mx": "mx",
        "projection": "projection",
        "situ": "situ_" + scale,
        "fixed": scale,
    }
    by_arm = {
        k: [quality(row) for row in runs[opt, name, seed]["records"]]
        for k, name in arms.items()
    }
    for metric in METRICS:
        for step in (*range(0, STEPS + 1, 100), "late"):
            values = {
                k: (
                    mean(r[metric] for r in samples[-3:])
                    if step == "late"
                    else samples[step // 100][metric]
                )
                for k, samples in by_arm.items()
            }
            yield {
                "optimizer": opt,
                "scale": scale,
                "seed": seed,
                "metric": metric,
                "step": step,
                **values,
                **contrasts(values),
            }


def endpoints(runs, arms):
    pairs, stats, points = [], [], []
    for opt in OPTIMIZERS:
        bounds = margins([runs[opt, "mx", s] for s in SEEDS])
        for arm in arms:
            group = []
            for seed in SEEDS:
                r = runs[opt, arm, seed]
                key = {"optimizer": opt, "arm": arm, "seed": seed}
                comp = contrast(runs[opt, "mx", seed], r)
                group.append(comp)
                m = metrics(r)
                pairs.append(
                    {
                        **key,
                        **{
                            k: m[k]
                            for k in (
                                *METRICS,
                                "rate_ktps",
                                "peak_gib",
                                "clipped_pct",
                                "peak_grad",
                            )
                        },
                        **{"delta_" + k: v for k, v in comp.items() if k != "seed"},
                    }
                )
                for p in r["records"]:
                    points.append(
                        {
                            **key,
                            "step": p["step"],
                            **quality(p),
                            "grad_norm": p.get("grad_norm_mean"),
                            "clip_count": p.get("clipped"),
                        }
                    )
            result = limits(group, bounds)
            samples = pairs[-len(SEEDS) :]
            info = {
                "optimizer": opt,
                "arm": arm,
                **{
                    k: mean(r[k] for r in samples)
                    for k in (*METRICS, "rate_ktps", "peak_gib", "clipped_pct")
                },
                "peak_grad": max(r["peak_grad"] for r in samples),
                **{
                    "delta_" + k: v
                    for k, v in result.items()
                    if k.endswith(("loss", "accuracy_pp", "gib"))
                },
                **{
                    k: result[k]
                    for k in ("speedup", "loss_margin", "accuracy_margin_pp", "within")
                },
            }
            if arm == "mx":
                info["within"] = None
            stats.append(info)
            print(
                opt, arm, info["delta_loss"], info["delta_accuracy_pp"], info["within"]
            )
    return pairs, stats, points


def report(base, root):
    runs = load(base, root)
    pairs, stats, points = endpoints(runs, ARMS)
    ablation = [
        item
        for opt in OPTIMIZERS
        for seed in SEEDS
        for scale in SCALES
        for item in factorial(runs, opt, seed, scale)
    ]
    aggregate = []
    for opt in OPTIMIZERS:
        for scale in SCALES:
            for metric in METRICS:
                for step in (*range(0, STEPS + 1, 100), "late"):
                    rows = [
                        r
                        for r in ablation
                        if (r["optimizer"], r["scale"], r["metric"], r["step"])
                        == (opt, scale, metric, step)
                    ]
                    if sorted(r["seed"] for r in rows) != list(SEEDS):
                        raise ValueError("Unpaired effects")
                    row = {
                        "optimizer": opt,
                        "scale": scale,
                        "metric": metric,
                        "step": step,
                    }
                    for k in (
                        "joint",
                        "projection_at_mx",
                        "projection_at_nv",
                        "situ_at_mx",
                        "situ_at_nv",
                        "projection_mean",
                        "situ_mean",
                        "interaction",
                    ):
                        row[k] = mean(r[k] for r in rows)
                        row[k + "_sd"] = stdev(r[k] for r in rows)
                    aggregate.append(row)
    for name, data in (
        ("seeds", pairs),
        ("summary", stats),
        ("trajectory", points),
        ("effects", ablation),
        ("means", aggregate),
    ):
        write(root, name, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    report(args.base, args.root)
