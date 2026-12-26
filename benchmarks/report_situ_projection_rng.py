"""Check exact E128 seed placement and summarize interleaved and sustained runs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from . import report_situ_neighbors as earlier
from .report_nvfp4_tail import write
from .report_situ_h128_pool import crossing, sustained
from .report_situ_panels import late_pairs
from .score_nvfp4_goal import quantile
from .train_situ_projection_rng import REMOVED, ROLES, ROOT, control, verify

TESTS = (
    ("seed_muon", "muon", "materialized", False),
    ("seed_adamw", "adamw", "materialized", False),
    ("mx_muon", "muon", "mx", False),
    ("all_muon", "muon", "materialized", True),
    ("all_mx_muon", "muon", "mx", True),
    ("all_mx_adamw", "adamw", "mx", True),
)


def replay(folder, name, opt, base, all_paths):
    ref = control.study.load(control.REFERENCE)
    result = control.study.load(folder / f"{name}.json")
    assert result["reference"] == control.signature(control.REFERENCE)
    assert result["opt"] == opt and result["control"] == base
    assert result["gap_s"] == 4 and result["repeats"] == 32
    assert result["roles"] == list(ROLES if all_paths else ROLES[:2])
    assert result["reverse"] == (opt == "muon")
    assert result["orders"] == [
        order.translate(str.maketrans("AB", "BA")) if result["reverse"] else order
        for order in control.study.scale.job.ORDERS
    ]
    assert len(result["groups"]) == 4
    assert [row["step"] for row in result["checks"]] == [12, 140, 268, 396, 524]
    assert all(
        result[k] == ref[k]
        for k in (
            "data",
            "init",
            "params",
            "tokens",
            "steps",
            "seed",
            "validation",
            "torch",
        )
    )
    candidate = "publish"
    rewrites = result["counts"][candidate]
    expected_bytes = REMOVED if all_paths else 4 * 4 * (2 * 256 + 32768 * 768 * 4 // 8)
    assert rewrites["bytes"] == expected_bytes
    assert all(rewrites.get(k, 0) == (4 if k in result["roles"] else 0) for k in ROLES)
    assert not any(result["counts"][base].get(k, 0) for k in ROLES)
    row = {"name": name, "opt": opt, "control": base, "removed_bytes": expected_bytes}
    joined = {}
    for role, key in (("baseline", base), ("inline", candidate)):
        recipe = "mx" if key == "mx" else "nv"
        study = control.study.load(control.ROOT / opt / f"{recipe}711.json")
        assert result["device"] == study["device"]
        assert result["history"][key] == study["history"][:524]
        if opt == "muon":
            k = "mx" if key == "mx" else "publish"
            for test, old in zip(result["checks"], ref["checks"], strict=True):
                assert test["validation"][key] == old["validation"][k]
        samples = [t for g in result["groups"] for t in g[key]]
        assert (
            len(samples) == 16
            and min(samples) > 0
            and all(len(g[key]) == 4 for g in result["groups"])
        )
        for p in (50, 95, 99):
            row[f"{role}_p{p}_ms"] = quantile(samples, p / 100)
        times = result["phase_ms"][key]
        assert len(times) == 16 and all(len(t) == 3 and min(t) > 0 for t in times)
        for i, label in enumerate(("forward", "backward", "optimizer")):
            row[f"{role}_{label}_ms"] = median(t[i] for t in times)
        joined[role] = median(t[0] + t[1] for t in times)
    row["speed"] = row["baseline_p50_ms"] / row["inline_p50_ms"]
    row["fb_speed"] = joined["baseline"] / joined["inline"]
    row["inline_targets_s"] = 32768000 / row["inline_p50_ms"]
    for i, g in enumerate(result["groups"], 1):
        row[f"group{i}"] = median(g[base]) / median(g[candidate])
    return row


def report(folder, partial):
    tables = defaultdict(list)
    for spec in TESTS:
        if partial and not (folder / f"{spec[0]}.json").exists():
            continue
        row = replay(folder, *spec)
        tables["replay"].append(row)
        print(
            row["name"],
            round(row["speed"], 5),
            round(row["fb_speed"], 5),
            round(row["inline_targets_s"]),
        )
    for opt in ("muon", "adamw"):
        comparisons = []
        controls = []
        for seed in control.SEEDS:
            dest = folder / opt / f"inline{seed}.json"
            if partial and not dest.exists():
                continue
            mx, nv = (
                earlier.checked(control.ROOT / opt / f"{r}{seed}.json", opt, seed, r)
                for r in ("mx", "nv")
            )
            run = earlier.checked(dest, opt, seed, "nv")
            n = verify(run, nv, mx)
            speed = sustained(mx, run)
            speed["unchanged_steps"] = n
            speed["vs_ordinary_nv"] = sustained(nv, run)["speed"]
            tables["sustained"].append(speed)
            for key, r in (("mx", mx), ("nv", nv), ("inline", run)):
                tables["performance"].append(
                    dict(earlier.metric.performance(r), recipe=key)
                )
            points = list(earlier.metric.points(mx, run))
            tables["points"].extend(points)
            tables["late"].extend(late_pairs(points))
            for view in ("native", "bf16"):
                tables["crossings"].append(crossing(points, view))
            comparisons.extend(points)
            controls.append(mx)
            print(
                opt,
                seed,
                n,
                round(speed["speed"], 4),
                speed["above_130"],
                round(speed["vs_ordinary_nv"], 4),
            )
        if len(controls) == 3:
            margins = control.study.load(control.ROOT / opt / "margins.json")
            assert margins == control.frozen(controls)
            tables["summary"].extend(earlier.metric.comparisons(comparisons, margins))
    if not partial:
        assert len(tables["sustained"]) == len(tables["replay"]) == 6
    for name, rows in tables.items():
        if rows:
            write(folder / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report(args.out, args.partial)
