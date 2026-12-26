"""Audit forward-only interventions, phase timing and matched-time learning."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median, quantiles, stdev

from . import profile_tail_mixed as profile
from . import tail_mixed_study as mixed
from .report_nvfp4_tail import write
from .report_tail_precision import (
    ORDERS,
    THRESHOLDS,
    bounds,
    first_window,
    scores,
    window,
)

study, train, root = mixed.study, mixed.train, mixed.DEST
ARMS = ("pre", *mixed.CASES)
SEEDS = study.SEEDS


def read(case, seed):
    if case in ("pre", "mx"):
        path = train.h.path(study.ROOT, case, seed)
        r = train.s.first.policy.control(study.ROOT, case, seed)
    else:
        path = root / case / f"{seed}.json"
        r = json.loads(path.read_text())
        train.validate(r, train.s.first.policy.control(study.ROOT, "pre", seed), case)
    return r, sha256(path.read_bytes()).hexdigest()


def timing(case, seed, ids, board):
    t = json.loads((profile.DEST / f"{case}-{seed}.json").read_text())
    meta = t["metadata"]
    a, b = ("mx", case) if seed % 2 else (case, "mx")
    fp = sha256(
        Path(profile.__file__).read_bytes() + profile.bench.fingerprint().encode()
    ).hexdigest()
    if (
        meta["reference"] != {arm: ids[arm, seed] for arm in (a, b)}
        or (
            meta["board"],
            meta["A"],
            meta["B"],
            meta["seed"],
            meta["profiler"],
            meta["source"],
        )
        != (board, a, b, seed, fp, mixed.source())
        or (t["repeats"], t["gap_s"], t["clock"]) != (6, 4, "cuda")
        or [g["order"] for g in t["groups"]] != list(ORDERS)
    ):
        raise ValueError("Timing identity changed")
    labels = {a: "A", b: "B"}
    data = {"seed": seed, "arm": case}
    phases = []
    for k, arm in enumerate(("mx", case)):
        vals = [z for g in t["groups"] for z in g[labels[arm]]]
        if (
            len(vals) != 16
            or any(len(g[labels[arm]]) != 4 for g in t["groups"])
            or any(not isfinite(v) or v <= 0 for v in vals)
            or len(t[arm]["phases"]["samples"]) != 16
            or not t[arm]["state500"]
            or not t[arm]["phases"]["state518"]
        ):
            raise ValueError("Unexpected sample count or value")
        prefix = ("mx", "candidate")[k]
        percentiles = quantiles(vals, n=100, method="inclusive")
        for pct, v in zip((50, 95, 99), t[arm]["percentiles_ms"], strict=True):
            if v != percentiles[pct - 1]:
                raise ValueError("Percentiles disagree with group samples")
            data[f"{prefix}_p{pct}"] = v
        phases.append(
            {"seed": seed, "pair": case, "arm": arm, **t[arm]["phases"]["median"]}
        )
    ratios = [median(g[labels[case]]) / median(g[labels["mx"]]) for g in t["groups"]]
    data.update(
        speed=1 / median(ratios), slowest=1 / max(ratios), fastest=1 / min(ratios)
    )
    return data, phases, (t["mx"]["state500"], t["mx"]["phases"]["state518"])


def effect(arm, key, values):
    diff = mean(values)
    ci = 3.182446305 * stdev(values) / 2
    return {
        "arm": arm,
        "metric": key,
        "mean": diff,
        "lo": diff - ci,
        "hi": diff + ci,
        "favorable": sum(v > 0 if key.endswith("accuracy") else v < 0 for v in values),
    }


def report(cases, quality):
    limits = train.h.tail_margins.check(study.ROOT)
    results = {}
    ids = {}
    metrics = {}
    for seed in SEEDS:
        for case in ("mx", *cases):
            r, identity = read(case, seed)
            results[case, seed] = r
            ids[case, seed] = identity
            study.match(r, results["mx", seed])
            metrics[case, seed] = scores(r)
        if len({results[c, seed]["final"] for c in ("mx", *cases)}) != len(cases) + 1:
            raise ValueError("Duplicate model")
        if len({results[c, seed]["rng"] for c in cases}) != 1:
            raise ValueError("NVFP4 rounding streams diverged")
    summaries = []
    effects = []
    for case in ("mx", *cases):
        row = {"arm": case}
        for key in metrics[case, SEEDS[0]]:
            if key not in ("wall_s", "steady_tps"):
                row[key] = mean(metrics[case, s][key] for s in SEEDS)
        diff = [
            {
                k: metrics[case, s][k] - metrics["mx", s][k]
                for k in ("native_loss", "native_accuracy")
            }
            for s in SEEDS
        ]
        row.update(
            {k: v if case != "mx" else None for k, v in bounds(diff, limits).items()}
        )
        summaries.append(row)
        if case not in ("mx", "pre"):
            for key in (
                "late_native_loss",
                "late_native_accuracy",
                "late_common_loss",
                "late_common_accuracy",
            ):
                effects.append(
                    effect(
                        case,
                        key,
                        [metrics[case, s][key] - metrics["pre", s][key] for s in SEEDS],
                    )
                )
    if set(cases) == set(ARMS):
        for key in (
            "late_native_loss",
            "late_native_accuracy",
            "late_common_loss",
            "late_common_accuracy",
        ):
            for a, b in (("both", "vo"), ("both", "gate"), ("vo", "gate")):
                effects.append(
                    effect(
                        f"{a}-{b}",
                        key,
                        [metrics[a, s][key] - metrics[b, s][key] for s in SEEDS],
                    )
                )
            effects.append(
                effect(
                    "interaction",
                    key,
                    [
                        metrics["both", s][key]
                        - metrics["gate", s][key]
                        - metrics["vo", s][key]
                        + metrics["pre", s][key]
                        for s in SEEDS
                    ],
                )
            )
    for row in summaries:
        print(
            row["arm"],
            row["late_native_loss"],
            row["late_native_accuracy"],
            row["late_common_loss"],
            row["pass_loss"],
            row["pass_accuracy"],
        )
    write(root / "summary.csv", summaries)
    if effects:
        write(root / "effects.csv", effects)
    write(
        root / "windows.csv",
        [
            {"arm": arm, "seed": seed, "step": n, **window(run, n)}
            for (arm, seed), run in results.items()
            for n in range(500, 3001, 100)
        ],
    )
    if quality:
        return
    checks = {}
    timings = []
    phases = []
    times = []
    thresholds = []
    for case in cases:
        by_board = {}
        for seed in SEEDS[:2]:
            board = results[case, seed]["board"]
            rate, ph, control = timing(case, seed, ids, board)
            if checks.setdefault(seed, control) != control:
                raise ValueError("Control trajectory changed")
            by_board[board] = rate
            timings.append(rate)
            phases.extend(ph)
        for seed in SEEDS:
            ref = results["mx", seed]
            candidate = results[case, seed]
            rate = by_board[ref["board"]]
            speed = rate["speed"]
            late = []
            for end in range(2000, 3001, 100):
                a = window(ref, min(end, end / speed))
                b = window(candidate, min(end, end * speed))
                late.append(b["native_loss"] - a["native_loss"])
            times.append(
                {
                    "case": case,
                    "seed": seed,
                    "speed": speed,
                    "mx_steps": min(3000, 3000 / speed),
                    "candidate_steps": min(3000, 3000 * speed),
                    "native_loss": late[-1],
                    "native_accuracy": b["native_accuracy"] - a["native_accuracy"],
                    "late_mean": mean(late),
                    "late_better": sum(t < 0 for t in late),
                }
            )
            for target in THRESHOLDS:
                v = {"case": case, "seed": seed, "target": target}
                for name, r, ms in (
                    ("mx", ref, rate["mx_p50"]),
                    ("candidate", candidate, rate["mx_p50"] / speed),
                ):
                    step = first_window(r["records"], target)
                    v[name + "_step"] = step
                    v[name + "_s"] = ms * step / 1000 if step else None
                thresholds.append(v)
    for name, rows in (
        ("timings", timings),
        ("phases", phases),
        ("equal_time", times),
        ("targets", thresholds),
    ):
        write(root / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quality", action="store_true")
    p.add_argument("--cases", nargs="+", choices=mixed.CASES, default=mixed.CASES)
    args = p.parse_args()
    with mixed.experiment():
        report(("pre", *args.cases), args.quality)
