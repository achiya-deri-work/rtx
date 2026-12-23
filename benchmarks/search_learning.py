"""Measure time to useful schedules and fit offline, architecture-split search priors."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import median

from .index_interactions import fold

MLP = "mxfp8_recompute_mlp"
EXPERT = "mxfp8_balanced_experts"
ROUTE = "balanced_routing"


def write(path, result):
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def read_archive(root, run):
    path = root / run["run"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != run["digest"]:
        raise ValueError(f"archive changed {path}")
    with gzip.open(path, "rt") as f:
        return json.load(f)


def event_times(data):
    def seconds(event):
        return datetime.fromisoformat(event["recorded_at"]).timestamp()

    starts = {
        e["session_id"]: seconds(e) for e in data["sessions"] if e["event"] == "start"
    }
    ends = {
        e["session_id"]: seconds(e) for e in data["sessions"] if e["event"] == "finish"
    }
    times = {}
    for e in data["events"]:
        if e["kind"] == "candidate_completed":
            sid = e["session_id"]
            times[e["payload"]["observation_id"]] = seconds(e) - starts[sid]
    return times, {k: v - starts[k] for k, v in ends.items()}


def snapshot(source, out):
    with closing(
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        runs = list(db.execute("SELECT * FROM runs ORDER BY run"))
        sessions = {s["session"]: dict(s) for s in db.execute("SELECT * FROM searches")}
        trials = defaultdict(list)
        for t in db.execute("""SELECT session,seq,observation,strategy,config_id,parent,coordinate,
                config,status,eligible,median_ms,elapsed_s,json_extract(outcome,'$.compile_ms') AS compile_ms
                FROM trials ORDER BY session,seq"""):
            trials[t["session"]].append(dict(t))
        counts = dict(db.execute("SELECT fold,count(*) FROM runs GROUP BY fold"))
    with gzip.open(out, "wt", compresslevel=1) as f:
        for run in runs:
            spec = json.loads(run["spec"])
            if fold(spec) != run["fold"]:
                raise ValueError("fold mismatch")
            data = read_archive(source.parent, run)
            times, durations = event_times(data)
            for sid, wall in durations.items():
                s = sessions.pop(sid)
                rows = trials.pop(sid, [])
                if not rows:
                    raise ValueError("empty session")
                for i, t in enumerate(rows):
                    t["at"] = times[t.pop("observation")]
                    t["config"] = json.loads(t["config"])
                    if (
                        t["seq"] != i
                        or t["at"] < (rows[i - 1]["at"] if i else 0)
                        or t["at"] > wall
                    ):
                        raise ValueError(f"invalid time/order in {sid}")
                ctx = json.loads(s["context"])
                record = {
                    "session": sid,
                    "run": run["run"],
                    "spec": spec,
                    "model": run["model"],
                    "device": run["device"],
                    "effort": run["effort"],
                    "fold": run["fold"],
                    "family": s["family"],
                    "context": ctx,
                    "wall": wall,
                    "winner": s["winner"],
                    "winner_ms": s["winner_ms"],
                    "rows": rows,
                }
                f.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
        if sessions or trials:
            raise ValueError("missing journals")
    print(counts)


def load(root):
    with gzip.open(root / "sessions.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def quantiles(values):
    xs = sorted(v for v in values if v is not None)
    return {
        "n": len(xs),
        "p50": median(xs) if xs else None,
        "p90": xs[math.ceil(0.9 * len(xs)) - 1] if xs else None,
    }


def curve(session):
    rows = session["rows"]
    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        return None
    oracle = min(r["median_ms"] for r in eligible)

    def first(limit):
        return next(r for r in eligible if r["median_ms"] <= oracle * limit)

    result = {
        "wall_s": session["wall"],
        "trials": len(rows),
        "compile_s": sum((r["compile_ms"] or 0) / 1000 for r in rows),
        "gain": eligible[0]["median_ms"] / oracle,
    }
    for pct in (0, 1, 2, 5):
        r = first(1 + pct / 100)
        result[f"within_{pct}_s"] = r["at"]
        result[f"within_{pct}_trial"] = r["seq"] + 1
    winner = next((r for r in eligible if r["config_id"] == session["winner"]), None)
    result["winner_seen_s"] = winner["at"] if winner else None
    for t in (1, 2, 5, 10, 15, 30, 60):
        ms = min((r["median_ms"] for r in eligible if r["at"] <= t), default=None)
        result[f"regret_{t}s"] = ms / oracle - 1 if ms else None
    return result


def profile(data):
    groups = defaultdict(list)
    for s in data:
        groups[s["family"], "all"].append(s)
        groups[s["family"], s["effort"]].append(s)
        groups[s["family"], s["device"]].append(s)
    results = {}
    for (family, key), sessions in sorted(groups.items()):
        curves = [v for s in sessions if (v := curve(s))]
        results[family + "/" + key] = {
            "sessions": len(sessions),
            "no_eligible": len(sessions) - len(curves),
            "missing_compile": sum(
                r["compile_ms"] is None for s in sessions for r in s["rows"]
            ),
            "trial_status": dict(
                Counter(r["status"] for s in sessions for r in s["rows"])
            ),
            "compile_fraction": sum(c["compile_s"] for c in curves)
            / sum(c["wall_s"] for c in curves)
            if curves
            else None,
            "metrics": {k: quantiles(c[k] for c in curves) for k in curves[0]}
            if curves
            else {},
            "within_1pct_count": {
                str(t): sum(c["within_1_s"] <= t for c in curves)
                for t in (1, 2, 5, 10, 15, 30, 60)
            },
        }
    return results


def session_table(data, path):
    rows = []
    for s in data:
        row = {
            k: s[k] for k in ("session", "device", "model", "effort", "family", "fold")
        }
        row.update(
            trials=len(s["rows"]),
            wall_s=s["wall"],
            eligible=sum(r["eligible"] for r in s["rows"]),
            compile_s=sum((r["compile_ms"] or 0) / 1000 for r in s["rows"]),
            missing_compile=sum(r["compile_ms"] is None for r in s["rows"]),
        )
        row.update(curve(s) or {})
        rows.append(row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("profile", "mutations", "rank", "dense", "reliability")
    )
    p.add_argument("root", type=Path)
    p.add_argument("--db", type=Path)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage == "profile":
        if args.db is None:
            p.error("profile requires --db")
        snapshot(args.db, args.root / "sessions.jsonl.gz")
        data = load(args.root)
        write(args.root / "profile.json", profile(data))
        session_table(data, args.root / "sessions.csv")
    else:
        from . import search_ranker

        getattr(search_ranker, args.stage)(args.root, load(args.root))


if __name__ == "__main__":
    main()
