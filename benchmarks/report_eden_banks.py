"""Summarize fully matched E36 training cohorts without pooling checkpoints."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .eden_banks import POLICIES, check, file, paired
from .eden_matrix import OPTIMIZERS, SEEDS
from .report_eden_duration import METRICS, quality
from .report_eden_factorial import pair_limit
from .report_eden_matrix import curve, interpolate, write
from .run_eden_matrix import margins


def audit(root, steps, source):
    records = {}
    for opt in OPTIMIZERS:
        for policy in POLICIES:
            for seed in SEEDS:
                item = json.loads(file(root, opt, policy, seed).read_text())
                records[opt, policy, seed] = check(
                    item, opt, policy, seed, steps, source
                )
    paired(list(records.values()))
    return records


def metrics(run):
    records = run["records"]
    elapsed = curve(run)[-1][0]
    out = quality(records[-1])
    for k in METRICS:
        out["late_" + k] = mean(quality(r)[k] for r in records[-3:])
    out.update(
        rate_ktps=(run["steps"] - 100) * run["seq"] * run["batch"] / 1000 / elapsed,
        peak_gib=max(r["peak_allocated"] for r in records[2:]) / 2**30,
        clipped_pct=sum(r["clipped"] for r in records[1:]) * 100 / run["steps"],
        peak_grad=max(r["grad_norm_max"] for r in records[1:]),
    )
    for k in ("gate", "up", "down"):
        data = [r["bank_ranges"][k] for r in records]
        out[k + "_max"] = max(d["max"] for d in data)
        for stat in ("tiles", "above4", "above6", "below4", "below6"):
            out[k + "_" + stat] = sum(d[stat] for d in data)
    return out


def contrast(base, candidate):
    if base["seed"] != candidate["seed"] or base["optimizer"] != candidate["optimizer"]:
        raise ValueError("Unpaired training runs")
    a, b = metrics(base), metrics(candidate)
    ca, cb = curve(base), curve(candidate)
    t = min(ca[-1][0], cb[-1][0])
    sa, la, aa = interpolate(ca, t)
    sb, lb, ab = interpolate(cb, t)
    return {
        "seed": base["seed"],
        **{k: b[k] - a[k] for k in a if k.endswith(("loss", "accuracy_pp", "gib"))},
        "speedup": b["rate_ktps"] / a["rate_ktps"],
        "equal_time_s": t,
        "base_step": sa,
        "candidate_step": sb,
        "equal_time_loss": lb - la,
        "equal_time_accuracy_pp": ab - aa,
    }


def limits(rows, bounds):
    if sorted(r["seed"] for r in rows) != list(SEEDS):
        raise ValueError("All three independent seeds required")
    loss = pair_limit(rows, "loss")
    acc = pair_limit(rows, "accuracy_pp")
    return {
        **{k: mean(r[k] for r in rows) for k in rows[0] if k != "seed"},
        "upper_loss": loss,
        "lower_accuracy_pp": acc,
        "loss_margin": bounds["loss"],
        "accuracy_margin_pp": bounds["accuracy_pp"],
        "within": loss < bounds["loss"] and acc > -bounds["accuracy_pp"],
    }


def report(root, steps, source):
    runs = audit(root, steps, source)
    samples, curves, pairs, results = [], [], [], []
    for opt in OPTIMIZERS:
        bounds = margins([runs[opt, "mx", s] for s in SEEDS])
        for arm in POLICIES:
            for seed in SEEDS:
                run = runs[opt, arm, seed]
                key = {"optimizer": opt, "policy": arm, "seed": seed}
                samples.append({**key, **metrics(run)})
                curves.extend(
                    {**key, "step": p["step"], **quality(p)} for p in run["records"]
                )
        for ref, arm in (
            ("mx", "dynamic"),
            ("mx", "constant"),
            ("dynamic", "constant"),
        ):
            samples_opt = [
                contrast(runs[opt, ref, s], runs[opt, arm, s]) for s in SEEDS
            ]
            key = {"optimizer": opt, "reference": ref, "candidate": arm}
            pairs.extend({**key, **p} for p in samples_opt)
            results.append({**key, **limits(samples_opt, bounds)})
            print(
                opt,
                arm,
                "vs",
                ref,
                results[-1]["loss"],
                results[-1]["accuracy_pp"],
                results[-1]["within"],
            )
    for name, rows in zip(
        ("runs", "curves", "pairs", "summary"),
        (samples, curves, pairs, results),
        strict=True,
    ):
        write(root, name, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--steps", type=int, choices=(600, 3000), default=600)
    p.add_argument(
        "--source", help="Expected training fingerprint (defaults to checkout)"
    )
    a = p.parse_args()
    from .eden_banks import identity

    report(a.root, a.steps, a.source or identity())
