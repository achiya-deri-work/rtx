"""Read-only six-hour cohort analysis. No prediction changes or winner writes."""

import argparse
import gzip
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

from .analyze_interactions import analyze, controlled, paired_finalists
from .cohort_recheck import block_ratio, passes, shortlist
from .reverse_ablation import ACCEPT_SPEEDUP as T
from .reverse_ablation import ROUTE


def exact_tail(wins, n):
    """One-sided sign test against probability 1/2. A tie counts as a miss."""
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (2**n)


def holm(values):
    adjusted = {}
    previous = 0.0
    for i, (k, p) in enumerate(sorted(values.items(), key=lambda item: item[1])):
        previous = max(previous, min(1.0, p * (len(values) - i)))
        adjusted[k] = previous
    return adjusted


def replay_record(path, environments, nominations):
    with gzip.open(path, "rt") as f:
        r = json.load(f)
    case = r["case"]
    if (
        r["board"] != path.parent.name
        or r["env"] not in environments[r["board"]]
        or path.name != f"{case['model']}.json.gz"
        or (
            case["origin"] in ("contrast", "grouped")
            and nominations.get(case["model"]) != case
        )
        or case["source"] != r["env"]["source"]
        or r.get("invalid")
    ):
        raise ValueError(f"invalid replay {path}")
    plan = r["plan"]
    if plan["ids"][0] != case["parent"] or plan["ids"][-1] != case["winner"]:
        raise ValueError("changed endpoints")
    blocks = []
    rejected = []
    for b in r["blocks"]:
        if case["family"] == ROUTE and not b.get("changes", {}).get(case["winner"]):
            raise ValueError("missing assignment control")
        stats = block_ratio(plan, b)
        if stats is None:
            rejected.append(b["seed"])
        else:
            blocks.append(dict(seed=b["seed"], **stats))
    if len({b["seed"] for b in r["blocks"]}) != len(r["blocks"]):
        raise ValueError("duplicate seed")
    if len(r["blocks"]) > 16 or any(
        b["seed"] != 632915 + i for i, b in enumerate(r["blocks"])
    ):
        raise ValueError("unexpected seed sequence")
    n = len(blocks)
    wins = sum(b["best"] >= T for b in blocks)
    complete = len(set(plan["ids"])) == len(plan["ids"]) and None not in plan["ids"]
    result = {
        "device": r["board"],
        "screen_device": case["device"],
        "gpu": r["env"]["gpu"],
        "source": r["env"]["source"],
        "model": case["model"],
        "origin": case["origin"],
        "donor": case.get("donor"),
        "target": case.get(
            "target",
            case["donor"] if case["origin"] == "alternative" else case["model"],
        ),
        "fold": case.get("fold", "train"),
        "group": case["group"],
        "family": case["family"],
        "workload": case["context"]["workload"],
        "edits": case["edits"],
        "gate_backend": {
            key: cfg.get("gate_backend")
            for key, cfg in plan["configs"].items()
            if "gate_backend" in cfg
        },
        "ids": plan["ids"],
        "extra": plan["extra"],
        "complete": complete,
        "valid": n,
        "rejected_seeds": rejected,
        "blocks": blocks,
        "wins": wins,
        "changed_tokens": sum(
            sum(b.get("changes", {}).get(case["winner"], [])) for b in r["blocks"]
        ),
        "p": exact_tail(wins, n) if n == 12 and complete else 1.0,
    }
    if n:
        for key in ("parent", "best"):
            result[key] = median(b[key] for b in blocks)
        ids = plan["ids"]
        result["vs_controls"] = {
            k: median(b["ms"][k] / b["ms"][ids[-1]] for b in blocks)
            for k in plan["configs"]
            if k != ids[-1]
        }
    return result


def interaction_stats(rows):
    return {
        "valid": len(rows),
        "negative": sum(g["additive_ms"] < 0 for g in rows),
        "negative_joint_gain": sum(
            g["additive_ms"] < 0 and g["average"] > 1 for g in rows
        ),
        "negative_both_1p5": sum(
            g["additive_ms"] < 0 and passes(g["passes"]) for g in rows
        ),
        "any_joint_gain": sum(g["average"] > 1 for g in rows),
        "mean_1p5": sum(g["average"] >= T for g in rows),
        "both_1p5": sum(passes(g["passes"]) for g in rows),
        "both_2": sum(min(g["passes"]) >= 1.02 for g in rows),
    }


def mlp_shape(workload):
    return tuple(workload[k] for k in ("m", "k", "h", "o"))


def report(db, root):
    db.row_factory = sqlite3.Row
    old = analyze(db)
    result = {k: old[k] for k in ("scope", "attention", "matched_blocks", "prefixes")}
    leads = shortlist(db)
    result["shortlist"] = [
        {k: c[k] for k in ("model", "device", "session", "origin", "screen", "group")}
        for c in leads
    ]
    result["missing_native"] = [
        c["model"]
        for c in leads
        if not (root / c["device"] / f"{c['model']}.json.gz").exists()
    ]
    contrasts = defaultdict(list)
    for r in db.execute(
        "select c.*,r.fold from contrasts c join runs r using(run) where valid"
    ):
        v = controlled(r)
        for key in ("all", r["family"], r["fold"]):
            contrasts[key].append(v)
    result["interactions"] = {
        k: interaction_stats(rows) for k, rows in contrasts.items()
    }
    moves = defaultdict(Counter)
    for r in db.execute("""SELECT m.*,s.confirmation,s.winner FROM mutation_examples m
         JOIN searches s USING(run,session) WHERE m.strategy='grouped_mutation'"""):
        chosen = r["config_id"] == r["winner"]
        paired = paired_finalists(r) if chosen else []
        for key in ("all", r["family"], r["fold"], r["family"] + "/" + r["coordinate"]):
            moves[key].update(
                eligible=1,
                win=int(r["speedup"] >= T),
                loss=int(r["speedup"] < 1 / T),
                selected=int(chosen),
                paired=int(len(paired) >= 2),
                screened=int(r["speedup"] >= T and passes(paired)),
            )
    result["grouped"] = dict(moves)

    def query(q):
        return [dict(row) for row in db.execute(q)]

    result["trials"] = (
        query("""SELECT status,coalesce(json_extract(outcome,'$.metadata.screen_only'),0) screen,
        coalesce(json_extract(outcome,'$.metadata.sampling.collection.stationary'),1) stationary,
        eligible,count(*) n FROM trials GROUP BY 1,2,3,4""")
    )
    result["failures"] = (
        query("""SELECT t.family,t.status,t.coordinate, json_extract(t.config,'$.layout') layout,
        count(*) n,sum(case when s.winner=t.config_id then 1 else 0 end) selected
        FROM trials t join searches s using(run,session) WHERE t.status!='ok' GROUP BY 1,2,3,4""")
    )
    result["effort"] = (
        query("""SELECT family,strategy,count(*) n,sum(eligible) eligible,
        sum(case when s.winner=t.config_id then 1 else 0 end) selected,
        sum(t.elapsed_s) evaluation_seconds FROM trials t JOIN searches s USING(run,session,family)
        GROUP BY 1,2""")
    )
    environments = defaultdict(list)
    for board, env in db.execute("SELECT DISTINCT device,environment FROM runs"):
        environments[board].append(json.loads(env))
    nominations = {c["model"]: c for c in leads}
    result["replays"] = [
        replay_record(f, environments, nominations)
        for f in sorted(root.glob("50*/*.json.gz"))
    ]
    # An unseen saved-state workload can still have a familiar GEMM shape.
    train_shapes = Counter()
    train_workloads = []
    for row in db.execute("""SELECT s.context FROM searches s JOIN runs r USING(run)
                            WHERE r.fold='train' AND s.family='mxfp8_recompute_mlp'"""):
        workload = json.loads(row[0])["workload"]
        train_shapes[mlp_shape(workload)] += 1
        train_workloads.append(workload)
    for replay in result["replays"]:
        if replay["fold"] != "train":
            w = replay["workload"]
            if w in train_workloads:
                raise ValueError("transfer workload in training")
            replay["training_shape_count"] = train_shapes[mlp_shape(w)]
    # Native hypotheses use only the original 14 training nominations.
    # Unavailable, incomplete and nonstationary cases cannot improve the correction.
    original = {
        r["model"]: r
        for r in result["replays"]
        if r["device"] == r["screen_device"] and r["origin"] in ("contrast", "grouped")
    }
    result["incomplete_native"] = [
        i for i, r in original.items() if r["valid"] != 12 or not r["complete"]
    ]
    result["adjusted"] = holm(
        {str(c["model"]): original.get(c["model"], {}).get("p", 1.0) for c in leads}
    )
    result["verified"] = [
        i
        for i, r in original.items()
        if result["adjusted"][str(i)] <= 0.05 and not r["changed_tokens"]
    ]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    db = (a.cohort / "dataset.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db, uri=True)) as conn:
        conn.execute("BEGIN")
        d = report(conn, a.cohort / "analysis/replays")
    a.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(
        d["interactions"]["all"],
        d["grouped"]["all"],
        "missing",
        d["missing_native"],
        "verified",
        d["verified"],
    )


if __name__ == "__main__":
    main()
