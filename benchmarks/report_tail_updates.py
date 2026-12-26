"""Audit the 16-layer training repeats and derive the time-to-quality comparison."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from . import profile_tail_updates as bench
from . import report_nvfp4_tail as report
from . import view_nvfp4_tail as view
from .compare_situ_backward import ORDERS

ARMS = ("pre", *bench.PAIRS)
SEEDS = (713, 714)
THRESHOLDS = (0.86, 0.84, 0.82, 0.80, 0.78)


def average(rows, mode="native", metric="loss"):
    return mean(row[mode][metric] for row in rows)


def first_window(rows, threshold):
    # Earliest completed five-evaluation window at or below a fixed target.
    return next(
        (
            rows[i]["step"]
            for i in range(5, len(rows))
            if average(rows[i - 4 : i + 1]) <= threshold
        ),
        None,
    )


def quality(root):
    report.report(root, ARMS, SEEDS)
    view.build(root)
    runs = {}
    windows = []
    for seed in SEEDS:
        for arm in ARMS:
            raw = (root / f"{arm}-{seed}.json").read_bytes()
            run = json.loads(raw)
            if (run["depth"], run["steps"], run["warm"]) != (16, 3000, 300):
                raise ValueError("Changed depth or schedule")
            runs[seed, arm] = run, sha256(raw).hexdigest()
            records = run["records"]
            base = runs[seed, "pre"][0]["records"]
            for i in range(5, len(records)):
                values = {"seed": seed, "arm": arm, "step": records[i]["step"]}
                for m in ("native", "common"):
                    for k in ("loss", "accuracy"):
                        name = f"{m}_{k}"
                        values[name] = average(records[i - 4 : i + 1], m, k)
                        values[name + "_delta"] = values[name] - average(
                            base[i - 4 : i + 1], m, k
                        )
                windows.append(values)
    report.write(root / "windows.csv", windows)
    for row in windows:
        if row["step"] == 3000:
            print(
                row["arm"],
                row["seed"],
                *(
                    round(row[k], 6)
                    for k in (
                        "native_loss",
                        "native_loss_delta",
                        "native_accuracy",
                        "common_loss",
                        "common_loss_delta",
                    )
                ),
            )
    return runs


def timing(root, runs):
    costs = []
    times = []
    for seed in SEEDS:
        records = json.loads((root / f"timing-{seed}.json").read_text())
        if len({r["pre"]["state500"] for r in records.values()}) != 1:
            raise ValueError("Unmatched baseline state")
        for arm in bench.PAIRS:
            rec = records[arm]
            meta = rec["metadata"]
            keys = {"A": arm, "B": "pre"} if seed % 2 == 0 else {"A": "pre", "B": arm}
            if (
                rec["clock"] != "cuda"
                or rec["gap_s"] != 4
                or rec["repeats"] != 6
                or meta["script"]
                != sha256(Path(bench.__file__).read_bytes()).hexdigest()
            ):
                raise ValueError("Unmatched timing")
            if [g["order"] for g in rec["groups"]] != list(ORDERS):
                raise ValueError("Order mismatch")
            for k, name in keys.items():
                ref, identity = runs[seed, name]
                if (meta[k], meta["reference"][k], meta["board"], meta["sources"]) != (
                    name,
                    identity,
                    ref["board"],
                    ref["source"],
                ):
                    raise ValueError("Unmatched run")
                if not all(len(g[k]) == 4 and min(g[k]) > 0 for g in rec["groups"]):
                    raise ValueError("Incomplete group")

            def group(g, m, keys=keys):
                return median(g["A" if keys["A"] == m else "B"])

            ratios = [group(g, arm) / group(g, "pre") for g in rec["groups"]]
            cost = median(ratios)
            base_ms = rec["pre"]["median"]
            pooled = rec[arm]["median"] / base_ms
            costs.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "latency_ratio": cost,
                    "pooled": pooled,
                    "pre_ms": base_ms,
                    "pre_p95": rec["pre"]["p95"],
                    "pre_p99": rec["pre"]["p99"],
                    "candidate_ms": rec[arm]["median"],
                    "candidate_p95": rec[arm]["p95"],
                    "candidate_p99": rec[arm]["p99"],
                    "pre_mib": runs[seed, "pre"][0]["peak"] / 2**20,
                    "candidate_mib": runs[seed, arm][0]["peak"] / 2**20,
                    **{f"group_{i + 1}": v for i, v in enumerate(ratios)},
                }
            )
            for target in THRESHOLDS:
                row = {"seed": seed, "arm": arm, "threshold": target}
                for name, rate in (("pre", base_ms), ("candidate", base_ms * cost)):
                    n = first_window(
                        runs[seed, "pre" if name == "pre" else arm][0]["records"],
                        target,
                    )
                    row[name + "_steps"] = n
                    row[name + "_seconds"] = n * rate / 1000 if n else None
                times.append(row)
    report.write(root / "timings.csv", costs)
    report.write(root / "thresholds.csv", times)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=bench.ROOT)
    p.add_argument("--quality-only", action="store_true")
    a = p.parse_args()
    results = quality(a.root)
    if not a.quality_only:
        timing(a.root, results)
