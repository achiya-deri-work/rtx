"""Verify fixed-budget dense archives and summarize independent replay evidence."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .acquisition_cohort import task_name
from .acquisition_index import digest, validate
from .reverse_ablation import leaves
from .search_holdout import check_trial_match, replay_summary
from .search_learning import write

ORDERS = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]


def field_changes(before, after):
    baseline = dict(leaves(before["config"]))
    final = dict(leaves(after["config"]))
    return {
        field: [baseline.get(field), final.get(field)]
        for field in sorted(set(baseline) | set(final))
        if baseline.get(field) != final.get(field)
    }


def verify_replay(data, runs):
    expected = [r["promoted"] for r in runs]
    if data["picks"] != expected or any(x is None for x in expected):
        raise ValueError("missing or mismatched promotion")
    groups = data["groups"]
    if expected[0] == expected[1]:
        if groups or data["result"] != "identical":
            raise ValueError("unexpected comparison of identical schedules")
        return {"result": "identical", "gain": 1.0}
    if ["".join(row["arm"] for row in g) for g in groups] != ORDERS:
        raise ValueError("incomplete or reordered replay")
    summary = replay_summary(groups)
    if any(summary[k] != data.get(k) for k in summary):
        raise ValueError("inconsistent replay")
    if summary["result"] == "unstable":
        return {**summary, "groups": groups}
    blocks = [
        [median(r["ms"] for r in group if r["arm"] == arm) for arm in "AB"]
        for group in groups
    ]
    measured = {
        "current_ms": median(a for a, b in blocks),
        "guided_ms": median(b for a, b in blocks),
    }
    if summary["result"] == "learned" and all("wall_s" in r for r in runs):
        # Additional search time divided by measured savings for one use of this shape.
        extra = max(0, runs[1]["wall_s"] - runs[0]["wall_s"])
        measured["estimated_payback_calls"] = math.ceil(
            1000 * extra / median(a - b for a, b in blocks)
        )
    return {**summary, **measured, "groups": groups}


def summarize(root):
    manifest = digest(root / "plan.json")
    plan = json.loads((root / "plan.json").read_text())
    models = {p.name: digest(p) for p in root.glob("*_model.json")}
    totals = Counter()
    roles = defaultdict(Counter)
    pairs = []
    for board, tasks in plan["tasks"].items():
        for task in tasks:
            if task["arm"] != "acquisition":
                continue
            n = task["index"]
            model = plan["models"][n]
            spec = model["spec"]
            row = {
                "board": board,
                "model": n,
                "kind": "shared" if spec["experts"] else spec["recipe"],
            }
            runs = []
            for arm in ("current", "acquisition"):
                t = {**task, "arm": arm}
                path = root / board / (task_name(t) + ".json.gz")
                if not path.exists():
                    continue
                with gzip.open(path, "rt") as f:
                    r = json.load(f)
                validate(r, board, t, model, manifest, models)
                if (
                    r["fixed_trials"] != plan["fixed_trials"]
                    or r["seconds"] != plan["seconds"]
                ):
                    raise ValueError("wrong trial or time budget")
                runs.append(r)
                trials = r["records"]
                totals["searches"] += 1
                totals["trials"] += len(trials)
                totals["eligible"] += sum(t["eligible"] for t in trials)
                deriv = [
                    j
                    for j in r["jobs"]
                    if j["symbol"] == "compile_prequant_glu_derivative"
                ]
                totals["derivative_jobs"] += len(deriv)
                totals["derivative_builds"] += sum(
                    j.get("counts", {}).get("builds", 0) for j in deriv
                )
                pick = next(
                    (x for x in trials if x["eligible"] and x["cid"] == r["promoted"]),
                    None,
                )
                row["workload"] = r["context"]["workload"]
                row[arm] = {
                    "wall_s": r["wall_s"],
                    "wait_s": r["stats"].get("wait_s", 0),
                    "trials": len(trials),
                    "promoted": r["promoted"],
                    "advisor_s": r.get("advisor_s", 0),
                    "eligible": sum(t["eligible"] for t in trials),
                    "sha256": digest(path),
                    "selected_by": (pick["probe"] or pick["strategy"])
                    if pick
                    else None,
                }
                if pick:
                    row[arm]["delta_from_first_challenger"] = field_changes(
                        trials[1], pick
                    )
                if arm == "current":
                    continue
                by_id = {t["cid"]: t for t in trials}
                row["roles"] = {}
                for t, prep in zip(trials, r["prepares"], strict=True):
                    k = t["probe"]
                    if not k:
                        continue
                    parent = by_id[t["parent"]]
                    ratio = (
                        parent["ms"] / t["ms"]
                        if parent["eligible"] and t["eligible"]
                        else None
                    )
                    roles[k]["tested"] += 1
                    roles[k]["eligible"] += int(t["eligible"])
                    roles[k]["screen_wins"] += int(ratio is not None and ratio >= 1.015)
                    roles[k]["promoted"] += int(t["cid"] == r["promoted"])
                    row["roles"].setdefault(k, []).append(
                        {
                            "coordinate": t["coordinate"],
                            "cid": t["cid"],
                            "parent": t["parent"],
                            "changes": field_changes(parent, t),
                            "parent_ratio": ratio,
                            "new_jobs": prep["new"],
                        }
                    )
                for audit in r["dense_audit"]:
                    for key in ("raw", "duplicates", "rejected", "legal"):
                        roles[audit["role"]][key] += audit[key]
            if len(runs) == 2:
                for k in (
                    "env",
                    "seed",
                    "model_hashes",
                    "workers",
                    "depth",
                    "manifest_hash",
                    "board",
                    "spec",
                    "family",
                ):
                    if runs[0][k] != runs[1][k]:
                        raise ValueError(f"unmatched {k}")
                opening = (
                    runs[1]["decisions"][0]["trial"] if runs[1]["decisions"] else 0
                )
                if any(
                    x["cid"] != y["cid"]
                    for x, y in zip(
                        runs[0]["records"][:opening],
                        runs[1]["records"][:opening],
                        strict=False,
                    )
                ):
                    raise ValueError("cold opening changed")
                row["opening"] = opening
                row["env"] = {
                    k: v for k, v in runs[0]["env"].items() if k != "board_hash"
                }
                row["seed"] = runs[0]["seed"]
                row["workers"] = runs[0]["workers"]
                row["time_limit"] = runs[0]["seconds"]
                try:
                    check_trial_match(runs)
                except ValueError:
                    row["result"] = "incomplete"
                else:
                    replay = root / board / f"m{n:03}.replay.json"
                    if replay.exists():
                        data = json.loads(replay.read_text())
                        if data["model"] != n:
                            raise ValueError("wrong model")
                        row.update(verify_replay(data, runs))
                    else:
                        row["result"] = "pending"
            else:
                row["result"] = "pending"
            pairs.append(row)
            totals[row["result"]] += 1
    measured = [r for r in pairs if "gain" in r]
    if measured:
        totals["median_gain"] = median(r["gain"] for r in measured)
        for arm in ("current", "acquisition"):
            totals[arm + "_wall_s"] = sum(r[arm]["wall_s"] for r in measured)
    return {
        "manifest_hash": manifest,
        "benchmark_sources": {
            p.name: digest(p)
            for p in sorted((root / "snapshot" / "benchmarks").glob("*.py"))
        },
        "models": models,
        "totals": dict(totals),
        "roles": {k: dict(v) for k, v in roles.items()},
        "pairs": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = summarize(args.root)
    write(args.output or args.root / "dense_report.json", data)
    print(data["totals"])
    for p in data["pairs"]:
        print(
            p["board"], p["model"], p["kind"], p["result"], round(p.get("gain", 0), 4)
        )
