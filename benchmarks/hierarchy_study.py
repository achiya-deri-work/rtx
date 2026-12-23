"""Audit the hierarchical FFN panel and simulate extensive admission on historical trials."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from rtx.autotune._conditional import DIGEST, prior
from rtx.autotune._hierarchy import plateau
from rtx.autotune.outcomes import TrialOutcome

from .conditional_prior import evaluate
from .quality_promotion import ARMS
from .quality_release import score


def retrospective(db):
    """Use the same ordered prefix for both arms. Tail wall savings are estimates."""
    db.row_factory = sqlite3.Row
    groups = defaultdict(list)
    for r in db.execute("""SELECT run,session,trials.family,device,fold,seq,eligible,median_ms,trials.elapsed_s,json_extract(s.context,'$.workload') w
        FROM trials JOIN runs USING(run) JOIN searches s USING(run,session) WHERE effort='extensive' AND strategy!='final_challenger'
        ORDER BY run,session,seq"""):
        groups[r["run"], r["session"]].append(r)
    cases = []
    for rows in groups.values():
        if len(rows) <= 32:
            continue
        history = [
            SimpleNamespace(
                score=r["median_ms"],
                outcome=SimpleNamespace(timing_eligible=r["eligible"]),
            )
            for r in rows
        ]
        count = next(
            (
                i
                for i in range(32, len(rows), 8)
                if plateau(history[:i], json.loads(rows[0]["w"]))
            ),
            len(rows),
        )

        def best(n, rows=rows):
            return min(
                (r["median_ms"] for r in rows[:n] if r["eligible"]), default=None
            )

        a, b = best(count), best(len(rows))
        cases.append(
            {
                "family": rows[0]["family"],
                "device": rows[0]["device"],
                "fold": rows[0]["fold"],
                "full": len(rows),
                "admitted": count,
                "total_s": sum(r["elapsed_s"] for r in rows),
                "skipped_s": sum(r["elapsed_s"] for r in rows[count:]),
                "regret": a / b if b else None,
            }
        )
    return cases


def summary(cases):
    cut = [r for r in cases if r["full"] > r["admitted"]]
    return {
        "sessions": len(cases),
        "truncated": len(cut),
        "skipped_trials": sum(r["full"] - r["admitted"] for r in cut),
        "total_s": sum(r["total_s"] for r in cases),
        "skipped_s": sum(r["skipped_s"] for r in cut),
        "missed_1p5": sum(r["regret"] >= 1.015 for r in cut),
        "worst_ratio": max((r["regret"] for r in cut), default=None),
    }


def depth_trace(folder):
    (path,) = folder.glob("cache/mlp_effort/**/observations.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    history = [
        SimpleNamespace(
            score=r["outcome"]["median_ms"],
            outcome=TrialOutcome.from_dict(r["outcome"]),
        )
        for r in rows
    ]
    (workload,) = [
        s["workload"]
        for s in json.loads((folder / "result.json").read_text())["searches"]
    ]
    return [
        {
            "n": n,
            "stop": plateau(history[:n], workload),
            "best_ms": min(r.score for r in history[:n] if r.outcome.timing_eligible),
        }
        for n in (32, 48, 56, 64)
        if n <= len(history)
    ]


def deployed(root, ids):
    panel = json.loads((root / "panel.json").read_text())
    results = []
    for i in ids:
        case = panel[i]
        if not case["hierarchical"]:
            raise ValueError("wrong baseline")
        row = score(root, case, arms=ARMS[:2])
        checks = row["checks"]["quality"]
        if not checks["valid"]:
            raise ValueError(f"failed numerical checks for {i}")
        plans = {}
        for arm in ARMS[:2]:
            raw = json.loads((root / f"{i}-{arm}" / "result.json").read_text())
            plans[arm] = [
                (s["plan"] or {}).get("backend_search", {}).get("conditional")
                for s in raw["searches"]
            ]
            if not plans[arm] or any(
                k
                != (
                    DIGEST
                    if arm == "quality" or case.get("full_depth_control")
                    else None
                )
                for k in plans[arm]
            ):
                raise ValueError(f"unexpected policy for {i} {arm}")
        results.append(
            {
                "case": case,
                "env": row["env"],
                "checks": checks,
                "stats": row["stats"],
                "cold": row["cold"],
                "blocks": row["blocks"],
                "gap_s": row["gap"],
                "repeats": row["repeats"],
            }
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--admission-root", type=Path)
    p.add_argument("--admission-ids", type=int, nargs="+")
    p.add_argument("--guard-root", type=Path)
    p.add_argument("--depth-root", type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        cases = retrospective(db)
        d = {
            "prior": DIGEST,
            "ranking": {
                fold: evaluate(db, prior(), fold)
                for fold in ("train", "validation", "test")
            },
            "admission": {
                fold: summary([r for r in cases if fold in ("all", r["fold"])])
                for fold in ("all", "train", "validation", "test")
            },
            "sessions": cases,
        }
        print(d["admission"])
    if args.root:
        d["panel"] = deployed(args.root, args.ids)
        print("median", median(r["stats"]["speedup"] for r in d["panel"]))
    if args.admission_root:
        d["followup"] = deployed(args.admission_root, args.admission_ids)
    if args.guard_root:
        d["wide_guard"] = deployed(args.guard_root, [8])
    if args.depth_root:
        d["depth_control"] = deployed(args.depth_root, [4])
        d["depth_trace"] = {
            arm: depth_trace(args.depth_root / f"4-{arm}") for arm in ARMS[:2]
        }
    args.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
