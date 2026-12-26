"""Audit extended 8K training and report paired measured points at both budgets."""

import csv
from hashlib import sha256
from itertools import product
from math import floor
from statistics import mean

import numpy as np

from . import report_tail_batch as base
from . import tail_horizon as h
from .report_nvfp4_tail import write
from .report_tail_mixed import effect
from .report_tail_precision import bounds

SEEDS, ARMS = base.SEEDS, base.ARMS
BUDGETS = ("data", "time")
METRICS = base.METRICS
WINDOW = h.POINTS[-5:]


def audit_data(runs):
    """Compare the hashes of the actual CUDA inputs and check for duplicate rows."""
    train, extra, held = h.split(np.load(h.job.TOKENS, mmap_mode="r"))
    rows = []
    seen = set()
    for label, x in (("full_stream", train), ("extra", extra), ("heldout", held)):
        unique = {sha256(r.tobytes()).digest() for r in x.reshape(-1, 513)}
        digest = sha256(x.astype(np.int64)).hexdigest()
        previous = len(unique & seen)
        if previous:
            raise ValueError("Duplicate 513-byte sample across splits")
        for (s, a), r in runs.items():
            expected = h.batch.read(a, s)["heldout"] if label == "heldout" else r[label]
            if digest != expected:
                raise ValueError(("Changed data", label, s, a))
        rows.append(
            {
                "split": label,
                "examples": x.size // 513,
                "unique": len(unique),
                "overlap": previous,
                "sha256_int64": digest,
            }
        )
        seen.update(unique)
    return rows


def load():
    original = base.load()
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            if arm != "mx":
                base.verify_times(arm, 713 + (seed - 713) % 2, original)
            runs[seed, arm] = h.read(arm, seed)
        control = runs[seed, "mx"]
        for arm in ARMS:
            compare(control, runs[seed, arm])
        aligned(runs[seed, "pre"], runs[seed, "vo"])
    if (
        len({r["extra"] for r in runs.values()}) != 1
        or len({r["full_stream"] for r in runs.values()}) != 1
    ):
        raise ValueError("Different data across seeds")
    return runs


def compare(control, candidate):
    for k in ("board", "seed", "tokens", "full_stream", "extra"):
        if control[k] != candidate[k]:
            raise ValueError(("Different experiment", k))
    if control["arm"] != candidate["arm"] and control["prefix"] == candidate["prefix"]:
        raise ValueError("Duplicate candidate")


def aligned(a, b):
    def states(run):
        return {r["step"]: r["rng"] for r in run["scores"] if r["step"] in h.POINTS}

    if states(a) != states(b) or a["prefix_rng"] != b["prefix_rng"]:
        raise ValueError("Rounding draws differ at equal tokens")


def values(row):
    return {k: row[mode][metric] for k in METRICS for mode, metric in [k.split("_")]}


def vector_mean(rows):
    return {key: mean(r[key] for r in rows) for key in METRICS}


def series(run, budget):
    if budget not in BUDGETS:
        raise ValueError("Unknown budget")
    by_step = {v["step"]: v for v in run["scores"]}
    steps = (
        h.schedule(run["arm"], run["seed"])
        if budget == "time"
        else {n: n for n in h.POINTS}
    )
    return {n: by_step[steps[n]] for n in h.POINTS}


def performance(run):
    # Use the interval between 1500 and 4500, exclusive of all validations.
    rows = [v for v in run["intervals"] if v["end"] <= h.LIMIT]
    count = sum(v["end"] - v["begin"] for v in rows)
    if count != h.LIMIT - h.START:
        raise ValueError("Timing interval mismatch")

    def avg(k):
        return sum(v[k] * (v["end"] - v["begin"]) for v in rows) / count

    return {
        "ms": sum(v["seconds"] for v in rows) * 1000 / count,
        "peak_mib": run["peak"] / 2**20,
        "train_loss": avg("loss"),
        "grad_norm": avg("norm"),
        "clip": avg("clip"),
    }


def interpolate(records, step):
    """Five-score window on the original split, interpolated every 50 steps."""
    left = floor(step / 50) * 50
    fraction = (step - left) / 50

    def window(end):
        return vector_mean([records[i] for i in range(end - 200, end + 1, 50)])

    a = window(left)
    if not fraction:
        return a
    b = window(left + 50)
    return {k: a[k] + fraction * (b[k] - a[k]) for k in METRICS}


def sensitivity(runs):
    """Secondary stop-time analysis, separate from the new fixed endpoints."""
    with h.TIMINGS.open() as f:
        speed = {
            (int(r["seed"]), r["pair"]): float(r["speed"]) for r in csv.DictReader(f)
        }
    rows = []
    for seed, arm in product(SEEDS, ("pre", "vo")):
        reference, test = (
            {r["step"]: values(r) for r in runs[seed, a]["records"]}
            for a in ("mx", arm)
        )
        measured = speed[713 + (seed - 713) % 2, arm]
        for label, rate in (
            ("equal_data", 1),
            ("slower", measured * 0.98),
            ("measured", measured),
            ("faster", measured * 1.02),
        ):
            diffs = []
            for step in range(2000, 4001, 50):
                mx = interpolate(reference, step)
                candidate = interpolate(test, step * rate)
                diffs.append({k: candidate[k] - mx[k] for k in METRICS})
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "assumption": label,
                    "speed": rate,
                    "lower_loss_windows": sum(v["native_loss"] < 0 for v in diffs),
                    **vector_mean(diffs),
                }
            )
    return rows


def report():
    limits = h.batch.train.h.tail_margins.check(h.study.ROOT)
    runs = load()
    if h.job.TOKENS.exists():
        write(h.ROOT / "splits.csv", audit_data(runs))
    pts = []
    seeds = []
    summary = []
    effects = []
    old = []
    for seed, arm in product(SEEDS, ARMS):
        run = runs[seed, arm]
        old.append(
            {
                "seed": seed,
                "arm": arm,
                **performance(run),
                **vector_mean([values(v) for v in run["records"][-5:]]),
            }
        )
    for budget in BUDGETS:
        measured = {}
        for seed, arm in product(SEEDS, ARMS):
            group = series(runs[seed, arm], budget)
            for n, row in group.items():
                v = values(row)
                measured[seed, arm, n] = v
                pts.append(
                    {
                        "budget": budget,
                        "seed": seed,
                        "arm": arm,
                        "reference_step": n,
                        "actual_step": row["step"],
                        "targets": 8192 * row["step"],
                        **v,
                    }
                )
            late = vector_mean([measured[seed, arm, n] for n in WINDOW])
            seeds.append({"budget": budget, "seed": seed, "arm": arm, **late})
            measured[seed, arm, "late"] = late
        for arm in ARMS:
            means = vector_mean([measured[seed, arm, "late"] for seed in SEEDS])
            endpoint = [
                {
                    key: measured[s, arm, h.LIMIT][key]
                    - measured[s, "mx", h.LIMIT][key]
                    for key in METRICS
                }
                for s in SEEDS
            ]
            summary.append(
                {
                    "budget": budget,
                    "arm": arm,
                    **means,
                    **{
                        k: v if arm != "mx" else None
                        for k, v in bounds(endpoint, limits).items()
                    },
                }
            )
        for n, key in product((*h.POINTS, "late"), METRICS):
            for arm, ref in (("pre", "mx"), ("vo", "mx"), ("vo", "pre")):
                diffs = [
                    measured[s, arm, n][key] - measured[s, ref, n][key] for s in SEEDS
                ]
                effects.append(
                    {
                        "budget": budget,
                        "reference_step": n,
                        **effect(f"{arm}-{ref}", key, diffs),
                    }
                )
    for name, items in (
        ("points", pts),
        ("seeds", seeds),
        ("summary", summary),
        ("effects", effects),
        ("original", old),
        ("sensitivity", sensitivity(runs)),
    ):
        write(h.ROOT / (name + ".csv"), items)


if __name__ == "__main__":
    with h.batch.mixed.experiment():
        report()
