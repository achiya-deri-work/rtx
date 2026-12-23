"""Audit repeated cold searches and independently timed FFN deployments."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import geometric_mean, median

from .quality_promotion import SEED
from .quality_release import score

ARMS = ("current", "quality")


def overlap(left, right):
    """Compare only the common budget so a later plateau cannot improve overlap."""
    n = min(len(left), len(right))
    if not n:
        raise ValueError("empty search")
    first = next((i for i in range(n) if left[i] != right[i]), n)
    return {
        "prefix": first,
        "budget": n,
        "shared": len(set(left[:n]) & set(right[:n])),
    }


def read(root, index):
    case = json.loads((root / "panel.json").read_text())[index]
    if case["index"] != index or not case.get("hierarchical"):
        raise ValueError("expected a paired hierarchical search")
    return score(root, case, arms=ARMS)


def trace(root, index, arm, row):
    folder = root / f"{index}-{arm}"
    record = json.loads((folder / "result.json").read_text())
    (search,) = record["searches"]
    plan = search["plan"]["backend_search"]
    (journal,) = (folder / "cache").rglob("observations.jsonl")
    trials = [json.loads(line) for line in journal.read_text().splitlines()]
    events = [
        json.loads(line)
        for line in journal.with_name("events.jsonl").read_text().splitlines()
    ]
    if any(x["kind"] == "strategy_error" for x in events):
        raise ValueError("strategy error")
    (decision,) = [x["payload"] for x in events if x["kind"] == "winner_decision"]
    winner = row["cold"][arm]["winners"][search["family"]]
    if (
        decision["config_id"] != winner["search_id"]
        or winner["confirmation"] != "complete"
    ):
        raise ValueError("unconfirmed search winner")
    return {
        "revision": plan["hierarchy"],
        "source": record["env"]["source"],
        "first_observation": trials[0]["observation_id"],
        "ids": [o["config_id"] for o in trials],
        "strategies": [o["strategy"] for o in trials],
        "probes": {
            o["metadata"]["probe"]: {"trial": i, "ms": o["outcome"]["median_ms"]}
            for i, o in enumerate(trials, 1)
            if o["metadata"].get("probe")
        },
        "equivalent": decision.get("equivalent_challengers", []),
        "confirmed_ms": [
            {k: v["outcome"]["median_ms"] for k, v in r["outcomes"].items()}
            for r in decision["confirmation"]["rounds"]
        ],
        "winner": winner,
        "wall_s": record["wall"],
    }


def compare(runs):
    if len(runs) < 2 or len({x["first_observation"] for x in runs}) != len(runs):
        raise ValueError("need independent cold searches")
    if len({x["revision"] for x in runs}) != 1:
        raise ValueError("mixed search revisions")
    pairs = []
    for i, j in combinations(range(len(runs)), 2):
        a, b = runs[i], runs[j]
        result = overlap(a["ids"], b["ids"])
        k = result["prefix"]
        pairs.append(
            dict(
                result,
                pair=[i, j],
                diverged_at=[a["strategies"][k], b["strategies"][k]]
                if k < result["budget"]
                else None,
            )
        )
    return {
        "pairs": pairs,
        "median_prefix": median(r["prefix"] for r in pairs),
        "median_overlap": median(r["shared"] / r["budget"] for r in pairs),
        "distinct_deployments": len({r["winner"]["id"] for r in runs}),
        "runs": runs,
    }


def matched_positions(blocks):
    """Cancel a common warmup curve, with equal log weight for both launch orders."""
    if len(blocks) != 4:
        raise ValueError("need two mirrored pairs")
    pairs = []
    for i in (0, 2):
        a, b = blocks[i : i + 2]
        ratios = []
        for x, y, t, u in zip(a["order"], b["order"], a["ms"], b["ms"], strict=True):
            if {x, y} != set(ARMS) or min(t, u) <= 0:
                raise ValueError("invalid mirrored block")
            ratios.append(t / u if x == "current" else u / t)
        if len(ratios) != 8 or a["order"].count("current") != 4:
            raise ValueError("unbalanced block")
        pairs.append(geometric_mean(ratios))
    return {"pair_ratios": pairs, "ratio": geometric_mean(pairs)}


def deployment(row):
    return {
        "case": row["case"],
        "env": row["env"],
        "checks": row["checks"],
        "stats": row["stats"],
        "cold": row["cold"],
        "blocks": row["blocks"],
        "matched_positions": matched_positions(row["blocks"]),
        "target_warmup_ms": row.get("warmup_ms", 0),
        "repeats": row["repeats"],
        "batches": row["batches"],
    }


def finalist_audit(path):
    """Replay nominations on frozen eligible timings, without imputing new timings."""
    import sqlite3
    from collections import Counter, defaultdict
    from contextlib import closing

    from rtx.autotune._stable import challengers

    counts = defaultdict(Counter)
    misses = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        trials = defaultdict(dict)
        for session, cid, ms in db.execute("""
            SELECT session,config_id,median_ms FROM trials
            WHERE eligible=1 AND strategy!='final_challenger'
            ORDER BY session,seq
        """):
            trials[session][cid] = ms
        for session, family, fold, context, raw in db.execute("""
            SELECT session,family,fold,json_extract(context,'$.workload.backward_state'),confirmation
            FROM searches JOIN runs USING(run) WHERE family!='balanced_router_affinity'
        """):
            d = json.loads(raw)
            c = d.get("confirmation") if d else None
            name = family + ("/" + str(context) if context else "")
            groups = [counts["all"], counts[name], counts[fold]]

            def mark(label, groups=groups):
                for group in groups:
                    group[label] += 1

            mark("searched")
            if (
                not c
                or c["status"] != "complete"
                or c["invalid"]
                or c["timing_unreliable"]
            ):
                continue
            scores = trials[session]
            if len(scores) < 4:
                continue
            first = next(iter(scores))
            old = [first] + sorted(list(scores)[1:], key=lambda k: (scores[k], k))[:2]
            if (
                not all(set(r["outcomes"]) == set(old) for r in c["rounds"])
                or d["config_id"] not in old
            ):
                continue
            mark("audited")
            proposed = [first, *challengers(scores, first)]
            if set(proposed) == set(old):
                continue
            mark("changed")
            if d["config_id"] in proposed:
                continue
            mark("displaced")
            raw_best = old[1]
            ratios = [
                r["outcomes"][raw_best]["outcome"]["median_ms"]
                / r["outcomes"][d["config_id"]]["outcome"]["median_ms"]
                for r in c["rounds"]
            ]
            if min(ratios) > 1 and median(ratios) >= 1.015:
                mark("material")
            misses.append(
                {
                    "session": session,
                    "family": name,
                    "fold": fold,
                    "raw_over_winner": ratios,
                }
            )
    return {"counts": dict(counts), "displaced": misses}


def nominees(folder):
    """Check the final policy against the actual confirmation participants."""
    from types import SimpleNamespace

    from rtx.autotune._stable import challengers, early_reference
    from rtx.autotune.outcomes import TrialOutcome

    record = json.loads((folder / "result.json").read_text())
    workloads = {s["family"]: s["workload"] for s in record["searches"]}
    result = {}
    for p in (folder / "cache").rglob("observations.jsonl"):
        trials = [json.loads(line) for line in p.read_text().splitlines()]
        if not trials or trials[0]["family"] not in workloads:
            continue
        family = trials[0]["family"]
        scores = {
            o["config_id"]: o["outcome"]["median_ms"]
            for o in trials
            if TrialOutcome.from_dict(o["outcome"]).timing_eligible
        }
        first = next(iter(scores))
        use_anchor = early_reference(
            SimpleNamespace(family=family, workload=workloads[family])
        )
        expected = (
            [first] + challengers(scores, first)
            if use_anchor
            else [first] + sorted(list(scores)[1:], key=lambda k: (scores[k], k))[:2]
        )
        events = [
            json.loads(s) for s in p.with_name("events.jsonl").read_text().splitlines()
        ]
        (decision,) = [e["payload"] for e in events if e["kind"] == "winner_decision"]
        c = decision.get("confirmation") or {}
        actual = list(c["rounds"][0]["outcomes"]) if c.get("rounds") else []
        result[family] = {
            "observed": actual,
            "expected": expected,
            "match": set(actual) == set(expected),
            "early_reference": use_anchor,
        }
    return result


def study(roots, index, other, prior=None):
    rows = [read(root, index) for root in roots]
    first = rows[0]
    if any(r["env"] != first["env"] or r["case"] != first["case"] for r in rows):
        raise ValueError("different device, software or workload")
    if any(r.get("warmup_ms", 0) != first.get("warmup_ms", 0) for r in rows):
        raise ValueError("different replay protocol")
    folders = [p / f"{index}-quality" for p in roots]
    folders.extend(roots[0] / f"{i}-quality" for i in other)
    report = {
        "reference_winners": len(
            {tuple(sorted(r["arms"]["current"]["resolved"].items())) for r in rows}
        ),
        "seed": SEED,
        "nominees": [nominees(p) for p in folders],
        "repeat": compare(
            [trace(p, index, "quality", r) for p, r in zip(roots, rows, strict=True)]
        ),
        "replays": [deployment(r) for r in rows],
        "other": [deployment(read(roots[0], i)) for i in other],
    }
    if prior:
        # Historical full-depth control only suppresses stopping at trial 48.
        # Truncate each comparison to the actual common observation budget.
        previous = []
        for p, arms in zip(prior, [("quality",), ARMS], strict=True):
            r = read(p, index)
            if any(
                r["case"].get(k) != first["case"].get(k)
                for k in ("spec", "effort", "stock_policy")
            ) or any(
                r["env"][k] != v for k, v in first["env"].items() if k != "source"
            ):
                raise ValueError("different historical workload or hardware")
            previous.extend(trace(p, index, arm, r) for arm in arms)
        report["historical"] = compare(previous)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--index", type=int, default=4)
    parser.add_argument("--other", nargs="*", type=int, default=[])
    parser.add_argument("--prior", nargs=2, type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    report = study(args.roots, args.index, args.other, args.prior)
    if args.dataset:
        report["audit"] = finalist_audit(args.dataset)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
