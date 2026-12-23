"""Read-only interim analysis of the interaction cohort. All ratios favor larger."""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median


def paired_finalists(row):
    decision = json.loads(row["confirmation"]) or {}
    confirmation = decision.get("confirmation") or {}
    if confirmation.get("status") != "complete":
        return []
    ids = row["parent"], row["config_id"]
    for key in ("invalid", "timing_unreliable"):
        if set(ids).intersection(confirmation.get(key, [])):
            return []
    gains = []
    for trial in confirmation["rounds"]:
        timings = []
        for cid in ids:
            outcome = trial["outcomes"].get(cid, {}).get("outcome", {})
            stationary = (
                outcome.get("metadata", {})
                .get("sampling", {})
                .get("collection", {})
                .get("stationary")
            )
            ms = outcome.get("median_ms")
            if (
                outcome.get("status") != "ok"
                or stationary is False
                or not ms
                or not 0 < ms < math.inf
            ):
                return []
            timings.append(ms)
        gains.append(timings[0] / timings[1])
    return gains


def controlled(row):
    """Compare with the best alternative, including the parent, in each half."""
    records = json.loads(row["records"])
    order = [r["arm"] for r in records]
    if (
        len(order) != 8
        or order != order[::-1]
        or sorted(order[:4]) != list(range(4))
        or not all(r["eligible"] for r in records)
    ):
        raise ValueError("incomplete or unstable contrast")

    def gain(sample):
        times = {r["arm"]: r["outcome"]["median_ms"] for r in sample}
        return min(times[i] for i in range(3)) / times[3]

    return {
        "average": min(row["parent_ms"], row["a_ms"], row["b_ms"]) / row["joint_ms"],
        "passes": [gain(records[:4]), gain(records[4:])],
        "additive_ms": row["interaction_ms"],
    }


def summarize_moves(rows):
    return {
        "eligible": len(rows),
        "models": len({r["model"] for r in rows}),
        "initial_2pct": sum(r["speedup"] > 1.02 for r in rows),
        "selected": sum(r["selected"] for r in rows),
        "paired": sum(len(r["rounds"]) >= 2 for r in rows),
        "strong": sum(r["strong"] for r in rows),
        "evaluation_s": round(sum(r["elapsed_s"] for r in rows), 2),
    }


def movement(db):
    """Count each session once per exact thread-count transition."""
    by_change = defaultdict(lambda: defaultdict(list))
    for r in db.execute("""SELECT session,parent_config,config,speedup FROM mutation_examples
            WHERE family='mxfp8_balanced_experts' AND coordinate='movement_threads'"""):
        parent, child = json.loads(r["parent_config"]), json.loads(r["config"])
        a, b = parent.pop("movement_threads"), child.pop("movement_threads")
        if parent == child and a != b:
            by_change[f"{a}->{b}"][r["session"]].append(r["speedup"])
    result = {}
    for key, sessions in by_change.items():
        gains = [median(v) for v in sessions.values()]
        result[key] = {
            "sessions": len(gains),
            "faster": sum(v > 1 for v in gains),
            "over_2pct": sum(v > 1.02 for v in gains),
            "median": median(gains),
        }
    return result


def fused_components(root):
    """Sidecar only. No inferred whole-block or replay observations."""
    pattern = "*/m*/cache/runtime_winners/mxfp8_norm_mlp/*/*.json"
    records = {}
    per_model = defaultdict(list)
    for f in sorted([*root.glob(pattern), *(root / "fused_components").glob(pattern)]):
        item = json.loads(f.read_text())
        trials = item["metadata"]["trials"]
        # tune_norm alternates seed/ping-pong at warps 4,8,2,1 only
        # when both schedules exist. IDs above 3 establish this.
        if not any(int(i) > 3 for i in trials) or not trials.get("1"):
            continue
        device, case = f.parts[-7:-5]
        label = f"{device}/{case}"
        probe = trials["1"][0]
        timing = probe["timing"]
        key = {
            "trials": len(trials),
            "winner": item["config_id"],
            "four_warp_speedup": timing["paired_speedup"],
            "block_speedups": timing["block_speedups"],
            "max_relative_l2": max(probe["errors"]),
        }
        if label in records:
            if key != records[label]:
                raise ValueError(f"mixed fused records for {label}")
            continue
        records[label] = key
        per_model[case.split("-")[0]].append(timing["paired_speedup"])
    return {
        "records": records,
        "models": len(per_model),
        "median_by_model": median(median(v) for v in per_model.values())
        if records
        else None,
        "all_groups_faster": sum(
            min(r["block_speedups"]) > 1 for r in records.values()
        ),
    }


def analyze(db):
    db.row_factory = sqlite3.Row

    def scalar(query):
        return db.execute(query).fetchone()[0]

    scope = {
        "runs": scalar("SELECT count(*) FROM runs"),
        "models": scalar("SELECT count(DISTINCT model) FROM runs"),
        "fused": scalar(
            "SELECT count(*) FROM runs WHERE json_extract(spec,'$.recipe')='fused'"
        ),
        "trials": scalar("SELECT count(*) FROM trials"),
        "eligible": scalar("SELECT count(*) FROM trials WHERE eligible"),
        "grouped": scalar(
            "SELECT count(*) FROM trials WHERE strategy='grouped_mutation'"
        ),
        "attention": scalar("SELECT count(*) FROM attention"),
        "contrasts": scalar("SELECT count(*) FROM contrasts"),
    }
    moves = []
    groups = defaultdict(list)
    families = defaultdict(list)
    for r in db.execute("""
        SELECT m.run,m.device,m.fold,m.model,m.effort,m.family,m.seq,m.elapsed_s,
               m.coordinate,m.edits,m.ablations,m.config_id,m.parent,m.speedup,
               s.winner,s.confirmation
        FROM mutation_examples m JOIN searches s USING(session,run)
        WHERE m.strategy='grouped_mutation' ORDER BY m.run,m.session,m.seq
    """):
        selected = r["config_id"] == r["winner"]
        rounds = paired_finalists(r) if selected else []
        move = {
            k: r[k]
            for k in (
                "device",
                "fold",
                "model",
                "effort",
                "family",
                "seq",
                "elapsed_s",
                "coordinate",
                "speedup",
            )
        }
        move.update(
            edits=json.loads(r["edits"]),
            selected=selected,
            rounds=rounds,
            strong=r["speedup"] > 1.02 and len(rounds) >= 2 and min(rounds) > 1.02,
        )
        moves.append(move)
        groups[r["family"] + "/" + r["coordinate"]].append(move)
        families[r["family"]].append(move)
    contrasts = []
    for row in db.execute("""SELECT device,fold,model,effort,c.* FROM contrasts c
            JOIN runs USING(run) WHERE valid ORDER BY c.run,c.session"""):
        comp = {
            k: row[k]
            for k in ("device", "fold", "model", "effort", "family", "mutation")
        }
        comp.update(controlled(row))
        comp["edits"] = json.loads(row["edits"])
        contrasts.append(comp)
    # Count common prefix budgets only on searches which reached both.
    series = defaultdict(dict)
    for r in db.execute(
        "SELECT family,session,trials_seen,best_observed_ms FROM prefixes WHERE trials_seen IN (4,8,16,32,64) AND best_observed_ms>0"
    ):
        series[r["family"], r["session"]][r["trials_seen"]] = r["best_observed_ms"]
    prefixes = {}
    for a in (4, 8, 16, 32):
        gains = defaultdict(list)
        for (family, _), scores in series.items():
            if a in scores and a * 2 in scores:
                gains[family].append(scores[a] / scores[a * 2])
        for family, ratios in gains.items():
            prefixes[f"{family}/{a}-{a * 2}"] = {
                "n": len(ratios),
                "median": median(ratios),
                "over_2pct": sum(g > 1.02 for g in ratios),
            }
    # Same model and board. Different processes and clocks, unpaired observations.
    blocks = defaultdict(dict)
    for r in db.execute("SELECT device,model,effort,block_ms FROM runs"):
        blocks[r["device"], r["model"]][r["effort"]] = r["block_ms"]
    efforts = {}
    for a, b in (
        ("quick", "balanced"),
        ("quick", "thorough"),
        ("balanced", "thorough"),
        ("thorough", "extensive"),
    ):
        ratios = [v[a] / v[b] for v in blocks.values() if a in v and b in v]
        if ratios:
            efforts[a + "-" + b] = {
                "n": len(ratios),
                "median": median(ratios),
                "over_2pct": sum(g > 1.02 for g in ratios),
                "slower_2pct": sum(g < 1 / 1.02 for g in ratios),
            }
    stages = defaultdict(Counter)
    for r in db.execute("SELECT stage,timing FROM attention"):
        times = json.loads(r["timing"])
        stage = stages[r["stage"]]
        stage["records"] += 1
        if (
            times["paired_speedup"] > 1.02
            and len(times["block_speedups"]) == 4
            and min(times["block_speedups"]) > 1.01
        ):
            stage["screen"] += 1
    return {
        "scope": scope,
        "movement": movement(db),
        "grouped": summarize_moves(moves),
        "families": {k: summarize_moves(v) for k, v in families.items()},
        "groups": {k: summarize_moves(v) for k, v in groups.items()},
        "selected_over_2pct": [
            x for x in moves if x["selected"] and x["speedup"] > 1.02
        ],
        "controlled": {
            "valid": len(contrasts),
            "additive_synergy": sum(r["additive_ms"] < 0 for r in contrasts),
            "mean_over_2pct": sum(r["average"] > 1.02 for r in contrasts),
            "both_over_2pct": sum(min(r["passes"]) > 1.02 for r in contrasts),
            "both_over_1pct": sum(min(r["passes"]) > 1.01 for r in contrasts),
            "best": sorted(
                [r for r in contrasts if r["average"] > 1.02],
                key=lambda r: -min(r["passes"]),
            ),
        },
        "prefixes": prefixes,
        "matched_blocks": efforts,
        "attention": dict(stages),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument(
        "--fused-root",
        type=Path,
        help="Campaign root with separate norm MLP winner files",
    )
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("BEGIN")
        result = analyze(db)
    if args.fused_root:
        result["fused_components"] = fused_components(args.fused_root)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
