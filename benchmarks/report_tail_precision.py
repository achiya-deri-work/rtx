"""Audit four-seed trajectories, paired timing and time-to-quality estimates."""

import argparse
import json
from hashlib import sha256
from math import floor
from pathlib import Path
from statistics import mean, median, quantiles, stdev

from . import profile_tail_precision as bench
from . import tail_margins
from . import tail_precision as study
from .compare_situ_backward import ORDERS
from .report_nvfp4_tail import write
from .report_tail_updates import THRESHOLDS, first_window


def window(r, n=3000):
    t = n / 100
    i = floor(t)
    if not 5 <= t <= 30:
        raise ValueError(n)

    def value(key, metric, i):
        return mean(x[key][metric] for x in r["records"][i - 4 : i + 1])

    out = {}
    for key in ("native", "common"):
        for metric in ("loss", "accuracy"):
            a = value(key, metric, i)
            b = value(key, metric, min(30, i + 1))
            out[f"{key}_{metric}"] = a + (b - a) * (t - i)
    return out


def scores(r):
    t = r["records"][-1]
    values = {
        f"{k}_{m}": t[k][m] for k in ("native", "common") for m in ("accuracy", "loss")
    }
    values.update({f"late_{k}": v for k, v in window(r).items()})
    steady = r["records"][4:]
    values.update(
        peak_mib=r["peak"] / 2**20,
        wall_s=r["elapsed"],
        steady_tps=409600 * len(steady) / sum(t["seconds"] for t in steady),
        clipped=mean(t["clip_rate"] for t in r["records"][1:]),
        peak_grad_norm=max(t["max_norm"] for t in r["records"][1:]),
    )
    return values


def aggregate(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0] if k not in ("arm", "seed")}


def timing(root, arm, seed):
    rec = json.loads((root / f"paired-{arm}-{seed}.json").read_text())
    meta = rec["metadata"]
    g = rec["groups"]
    if (
        rec["clock"],
        rec["repeats"],
        rec["gap_s"],
        [t["order"] for t in g],
        meta["source"],
        meta["seed"],
    ) != ("cuda", 6, 4, list(ORDERS), bench.fingerprint(), seed):
        raise ValueError("Different timing protocol")
    names = ("mx", arm) if seed % 2 else (arm, "mx")
    if (meta["A"], meta["B"]) != names:
        raise ValueError("Unexpected order")
    labels = {name: key for key, name in zip(("A", "B"), names, strict=True)}
    ratios = [median(t[labels["mx"]]) / median(t[labels[arm]]) for t in g]
    speed = 1 / median(1 / x for x in ratios)
    data = {
        "seed": seed,
        "arm": arm,
        "speed": speed,
        **{f"group{i + 1}": v for i, v in enumerate(ratios)},
    }
    phases = []
    for name, label in labels.items():
        path = root / f"{name}-{seed}.json"
        if (
            sha256(path.read_bytes()).hexdigest() != meta["reference"][name]
            or study.read(root, name, seed)["board"] != meta["board"]
        ):
            raise ValueError("Timing changed")
        times = [x for t in g for x in t[label]]
        if len(times) != 16 or min(times) <= 0 or any(len(t[label]) != 4 for t in g):
            raise ValueError("Bad timing")
        prefix = "mx" if name == "mx" else "candidate"
        q = quantiles(times, n=100, method="inclusive")
        data.update(
            {
                f"{prefix}_p50": median(times),
                f"{prefix}_p95": q[94],
                f"{prefix}_p99": q[98],
            }
        )
        vals = rec[name]["phases"]
        if (
            not vals["state518"]
            or not rec[name]["state500"]
            or len(vals["samples"]) != 16
        ):
            raise ValueError("Invalid phase check")
        phases.append({"seed": seed, "pair": arm, "arm": name, **vals["median"]})
    data["pooled"] = data["mx_p50"] / data["candidate_p50"]
    return data, phases


def bounds(rows, margins):
    if len(rows) != 4:
        raise ValueError("Expected four matched seeds")

    def bound(k, sign):
        v = [r[k] for r in rows]
        return mean(v) + sign * margins["t95_3df"] * stdev(v) / 2

    loss = bound("native_loss", 1)
    acc = bound("native_accuracy", -1)
    return {
        "upper_loss": loss,
        "lower_accuracy": acc,
        "pass_loss": loss < margins["loss"],
        "pass_accuracy": acc > -margins["accuracy"],
    }


def report(root, arms, quality_only, *, dest=None):
    dest = root if dest is None else dest
    margins = tail_margins.check(root)
    pairs = []
    rows = []
    summaries = []
    times = []
    costs = []
    phases = []
    budgets = []
    curves = []
    controls = {}
    for arm in ("mx", *arms):
        by_board = {}
        if not quality_only and arm != "mx":
            for seed in study.SEEDS[:2]:
                t, p = timing(root, arm, seed)
                raw = json.loads((root / f"paired-{arm}-{seed}.json").read_text())
                identity = (raw["mx"]["state500"], raw["mx"]["phases"]["state518"])
                if controls.setdefault(seed, identity) != identity:
                    raise ValueError(
                        "Control states changed between paired timing runs"
                    )
                by_board[study.read(root, arm, seed)["board"]] = t
                times.append(t)
                phases.extend(p)
        for seed in study.SEEDS:
            base = study.read(root, "mx", seed)
            r = study.read(root, arm, seed)
            study.match(r, base)
            if r["final"] == r["init"]:
                raise ValueError("Model did not update")
            metrics = scores(r)
            rows.append({"seed": seed, "arm": arm, **metrics})
            for n in range(500, 3001, 100):
                curves.append({"seed": seed, "arm": arm, "step": n, **window(r, n)})
            if arm == "mx":
                continue
            mx = scores(base)
            paired = {
                "seed": seed,
                "arm": arm,
                **{k: v - mx[k] for k, v in metrics.items()},
            }
            pairs.append(paired)
            if quality_only:
                continue
            rate = by_board[r["board"]]
            ms = rate["mx_p50"]
            speed = rate["speed"]
            mx_steps = min(3000, 3000 / speed)
            candidate_steps = mx_steps * speed
            reference = window(base, mx_steps)
            candidate = window(r, min(3000, candidate_steps))
            # The order of training samples can move loss far more than one
            # precision change. Show sensitivity to the chosen stopping time.
            late = []
            for end in range(2000, 3001, 100):
                x = window(base, min(end, end / speed))
                y = window(r, min(end, end * speed))
                late.append(y["native_loss"] - x["native_loss"])
            budgets.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "timing_seed": rate["seed"],
                    "seconds": ms * mx_steps / 1000,
                    "mx_steps": mx_steps,
                    "candidate_steps": candidate_steps,
                    "late_mean_delta": mean(late),
                    "late_min_delta": min(late),
                    "late_max_delta": max(late),
                    "late_better_count": sum(t < 0 for t in late),
                    **{k: v - reference[k] for k, v in candidate.items()},
                }
            )
            for target in THRESHOLDS:
                result = {"seed": seed, "arm": arm, "threshold": target}
                for key, run, value in (("mx", base, ms), ("candidate", r, ms / speed)):
                    step = first_window(run["records"], target)
                    result[key + "_step"] = step
                    result[key + "_seconds"] = step * value / 1000 if step else None
                costs.append(result)
        summary = {"arm": arm, **aggregate([r for r in rows if r["arm"] == arm])}
        if arm != "mx":
            values = [r for r in pairs if r["arm"] == arm]
            summary.update(bounds(values, margins))
            summary.update({f"delta_{k}": v for k, v in aggregate(values).items()})
        else:
            for k in ("upper_loss", "lower_accuracy", "pass_loss", "pass_accuracy"):
                summary[k] = None
            for k in metrics:
                summary["delta_" + k] = 0
        print(summary)
        summaries.append(summary)
    for name, data in (
        ("seeds", rows),
        ("pairs", pairs),
        ("summary", summaries),
        ("windows", curves),
        ("timings", times),
        ("phases", phases),
        ("thresholds", costs),
        ("equal_time", budgets),
    ):
        if data:
            write(dest / f"{name}.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=list(study.ARMS)[1:], default=["pre"])
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--quality-only", action="store_true")
    a = p.parse_args()
    report(a.root, a.arms, a.quality_only)
