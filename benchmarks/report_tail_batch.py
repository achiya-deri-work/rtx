"""Paired fixed-data, interaction and fixed-time estimates for 8K training."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from statistics import mean, median, quantiles

from . import profile_tail_batch as profile
from . import tail_batch_study as batch
from .report_nvfp4_tail import write
from .report_tail_mixed import effect
from .report_tail_precision import ORDERS, THRESHOLDS, bounds, first_window, window

study = batch.study
ROOT = batch.DEST
ARMS = batch.CASES
SEEDS = study.SEEDS
METRICS = ("native_loss", "native_accuracy", "common_loss", "common_accuracy")


def verify_times(pair, seed, runs):
    record = json.loads((profile.DEST / f"{pair}-{seed}.json").read_text())
    meta = record["metadata"]
    names = profile.PAIRS[pair]
    order = names if seed % 2 else names[::-1]
    if (
        meta["A"],
        meta["B"],
        meta["seed"],
        meta["board"],
        meta["tokens_per_repeat"],
        meta["source"],
    ) != (*order, seed, runs[seed, 16, "mx"]["board"], 8192, profile.source()):
        raise ValueError("Timing identity mismatch")
    if (
        record["clock"],
        record["repeats"],
        record["gap_s"],
        [g["order"] for g in record["groups"]],
    ) != ("cuda", 3, 4, list(ORDERS)):
        raise ValueError("Timing protocol mismatch")
    labels = dict(zip(order, "AB", strict=True))
    out = {"pair": pair, "seed": seed}
    phases = []
    for i, k in enumerate(names):
        path = (
            batch.train.h.path(study.ROOT, "mx", seed)
            if k == "mx4"
            else batch.path(k, seed)
        )
        if sha256(path.read_bytes()).hexdigest() != meta["references"][k]:
            raise ValueError("Changed timing reference")
        ts = [t for g in record["groups"] for t in g[labels[k]]]
        r = record[k]
        if (
            len(ts) != 16
            or any(len(g[labels[k]]) != 4 for g in record["groups"])
            or any(not isfinite(t) or t <= 0 for t in ts)
            or r["updates"] != (500 if k == "mx4" else 250)
            or not r["state"]
            or len(r["phases"]["samples"]) != 16
            or not r["phases"]["end_state"]
        ):
            raise ValueError("Timing samples missing")
        q = quantiles(ts, n=100, method="inclusive")
        prefix = "test" if i else "ref"
        out.update({f"{prefix}_p{pct}": q[pct - 1] for pct in (50, 95, 99)})
        phases.append(
            {"pair": pair, "seed": seed, "recipe": k, **r["phases"]["median"]}
        )
    ratios = [
        median(g[labels[names[1]]]) / median(g[labels[names[0]]])
        for g in record["groups"]
    ]
    out.update(
        speed=1 / median(ratios), slowest=1 / max(ratios), fastest=1 / min(ratios)
    )
    return out, phases, (record["mx"]["state"], record["mx"]["phases"]["end_state"])


def load():
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            runs[seed, 8, arm] = batch.reference(arm, seed)[0]
            runs[seed, 16, arm] = batch.read(arm, seed)
        for b in (8, 16):
            base = runs[seed, b, "mx"]
            for arm in ARMS:
                study.match(runs[seed, b, arm], base)
            if runs[seed, b, "vo"]["rng"] != runs[seed, b, "pre"]["rng"]:
                raise ValueError("Stochastic streams differ")
        if len({runs[seed, b, arm]["final"] for b in (8, 16) for arm in ARMS}) != 6:
            raise ValueError("Duplicate final parameters")
    return runs


def report(quality):
    limits = batch.train.h.tail_margins.check(study.ROOT)
    runs = load()
    rows = []
    summary = []
    curves = []
    effects = []
    for b in (8, 16):
        for arm in ARMS:
            tests = []
            for seed in SEEDS:
                r = runs[seed, b, arm]
                scores = window(r)
                for u in range(500, 3001, 100):
                    curves.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "batch": b,
                            "targets": u * 4096,
                            "step": u * 8 // b,
                            **window(r, u),
                        }
                    )
                scores.update(
                    peak_mib=r["peak"] / 2**20,
                    clipped=mean(v["clip_rate"] for v in r["records"][1:]),
                )
                rows.append({"batch": b, "arm": arm, "seed": seed, **scores})
                tests.append(
                    {
                        "native_" + key: r["records"][-1]["native"][key]
                        - runs[seed, b, "mx"]["records"][-1]["native"][key]
                        for key in ("loss", "accuracy")
                    }
                )
            means = {key: mean(row[key] for row in rows[-4:]) for key in scores}
            summary.append(
                {
                    "batch": b,
                    "arm": arm,
                    **means,
                    **{
                        key: v if arm != "mx" else None
                        for key, v in bounds(tests, limits).items()
                    },
                }
            )
    for u in range(500, 3001, 500):
        for key in METRICS:
            scores = {k: window(v, u)[key] for k, v in runs.items()}

            def add(name, values, key=key, u=u):
                effects.append({"targets": u * 4096, **effect(name, key, values)})

            for a in ARMS:
                add(f"{a} 16-8", [scores[s, 16, a] - scores[s, 8, a] for s in SEEDS])
            for a, c in (("pre", "mx"), ("vo", "mx"), ("vo", "pre")):
                diffs = {
                    b: [scores[s, b, a] - scores[s, b, c] for s in SEEDS]
                    for b in (8, 16)
                }
                for b, vs in diffs.items():
                    add(f"{a}-{c} B{b}", vs)
                add(
                    f"{a}-{c} interaction",
                    [x - y for x, y in zip(diffs[16], diffs[8], strict=True)],
                )
    for name, items in (
        ("seeds", rows),
        ("summary", summary),
        ("effects", effects),
        ("windows", curves),
    ):
        write(ROOT / (name + ".csv"), items)
    if quality:
        return
    phases = []
    times = []
    fixed = []
    targets = []
    for seed in SEEDS[:2]:
        check = None
        for pair in profile.PAIRS:
            rec, ph, state = verify_times(pair, seed, runs)
            if check is not None and state != check:
                raise ValueError("Timing control drift")
            check = state
            phases.extend(ph)
            times.append(rec)
            for s in (seed, seed + 2):
                ref = runs[s, 8 if pair == "batch" else 16, "mx"]
                test = runs[s, 16, "mx" if pair == "batch" else pair]
                speed = rec["speed"]
                for threshold in THRESHOLDS:
                    row = {"seed": s, "pair": pair, "loss": threshold}
                    for label, r in (("ref", ref), ("test", test)):
                        step = first_window(r["records"], threshold)
                        # Each timing repeat covers 8,192 targets in either arm.
                        multiple = 2 if r["steps"] == 3000 else 1
                        row[label + "_step"] = step
                        row[label + "_s"] = (
                            step * rec[label + "_p50"] / (multiple * 1000)
                            if step is not None
                            else None
                        )
                    targets.append(row)
                gaps = []
                for n in range(2000, 3001, 100):
                    a = window(ref, min(n, n / speed))
                    b = window(test, min(n, n * speed))
                    gaps.append(b["native_loss"] - a["native_loss"])
                fixed.append(
                    {
                        "seed": s,
                        "pair": pair,
                        "speed": speed,
                        "ref_targets": min(3000, 3000 / speed) * 4096,
                        "test_targets": min(3000, 3000 * speed) * 4096,
                        "late_mean_loss_delta": mean(gaps),
                        "late_wins": sum(v < 0 for v in gaps),
                        **{k: b[k] - a[k] for k in a},
                    }
                )
    for name, items in (
        ("timings", times),
        ("phases", phases),
        ("fixed_time", fixed),
        ("targets", targets),
    ):
        write(ROOT / (name + ".csv"), items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quality", action="store_true")
    a = p.parse_args()
    with batch.mixed.experiment():
        report(a.quality)
