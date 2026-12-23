"""Incremental, CPU-only training data index for interaction_cohort archives."""

import argparse
import gzip
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from statistics import median

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
 run TEXT PRIMARY KEY, device TEXT, model INTEGER, effort TEXT, fold TEXT,
 spec TEXT, source TEXT, worker TEXT, environment TEXT, policy TEXT,
 block_ms REAL, replay_l2 REAL, peak_bytes INTEGER, elapsed_s REAL, digest TEXT);
CREATE TABLE IF NOT EXISTS searches(
 run TEXT, session TEXT PRIMARY KEY, family TEXT, context TEXT, status TEXT,
 stop_reason TEXT, winner TEXT, winner_ms REAL, confirmation TEXT);
CREATE TABLE IF NOT EXISTS trials(
 run TEXT, session TEXT, family TEXT, seq INTEGER, observation TEXT PRIMARY KEY,
 strategy TEXT, config_id TEXT, parent TEXT, coordinate TEXT, edits TEXT,
 ablations TEXT, config TEXT, features TEXT, status TEXT, eligible INTEGER,
 median_ms REAL, elapsed_s REAL, outcome TEXT);
CREATE INDEX IF NOT EXISTS trial_lookup ON trials(session,config_id);
CREATE TABLE IF NOT EXISTS attention(
 run TEXT, stage TEXT, base INTEGER, plan INTEGER, pack INTEGER, weight REAL,
 base_us REAL, candidate_us REAL, errors TEXT, overrides TEXT, timing TEXT);
CREATE TABLE IF NOT EXISTS contrasts(
 run TEXT, session TEXT, family TEXT, mutation TEXT, edits TEXT, valid INTEGER,
 parent_ms REAL, a_ms REAL, b_ms REAL, joint_ms REAL, interaction_ms REAL,
 records TEXT, arms TEXT, error TEXT);
CREATE VIEW IF NOT EXISTS prefixes AS
 SELECT r.fold,r.device,r.model,r.effort,t.run,t.session,t.family,t.seq+1 AS trials_seen,
 min(CASE WHEN t.eligible THEN t.median_ms END) OVER prefix AS best_observed_ms,
 sum(t.elapsed_s) OVER prefix AS evaluation_s,
 sum(t.eligible) OVER prefix AS eligible_trials
 FROM trials t JOIN runs r USING(run)
 WINDOW prefix AS (PARTITION BY t.session ORDER BY t.seq ROWS UNBOUNDED PRECEDING);
CREATE VIEW IF NOT EXISTS mutation_examples AS
 SELECT r.fold,r.device,r.model,r.effort,t.*,p.config AS parent_config,
 p.median_ms AS parent_ms,p.median_ms/t.median_ms AS speedup
 FROM trials t JOIN runs r USING(run)
 JOIN trials p ON p.session=t.session AND p.config_id=t.parent AND p.seq<t.seq
 WHERE p.eligible AND t.eligible;
"""


def encode(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


def fold(spec):
    # Keep all budgets, boards and pack variations of an architecture together.
    keys = ("width", "heads", "kv", "hidden", "experts", "top_k", "shared")
    key = encode([spec[k] for k in keys])
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "train"


def contrast_times(probe):
    records = probe.get("records", [])
    order = [r["arm"] for r in records]
    if (
        len(order) != 8
        or sorted(order[:4]) != list(range(4))
        or order != order[::-1]
        or len({a["config_id"] for a in probe["arms"]}) != 4
        or any(not r["eligible"] for r in records)
    ):
        return [None] * 5
    values = [
        median(r["outcome"]["median_ms"] for r in records if r["arm"] == i)
        for i in range(4)
    ]
    if not all(0 < v < math.inf for v in values):
        return [None] * 5
    base, a, b, joint = values
    return [*values, joint - a - b + base]


def insert(db, table, *row):
    db.execute(
        "INSERT INTO " + table + " VALUES (" + ",".join("?" * len(row)) + ")", row
    )


def add(db, path, manifest, run, digest):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    m, e = data["model"], data["effort"]
    env = data["env"]
    if (
        data["schema"] != 1
        or data["device"] != manifest["device"]
        or [m, e] not in manifest["queue"]
        or data["spec"] != manifest["models"][m]
        or path.name != f"m{m:03d}-{e}.json.gz"
        or env["source"] != manifest["source"]
        or env["uuid"].lower() != manifest["uuid"].removeprefix("GPU-").lower()
    ):
        raise ValueError(f"identity mismatch in {run}")
    checks = data["replay_errors"]
    if len(checks) != 2 or any(
        not v or not all(0 <= x <= 0.01 for x in v) for v in checks
    ):
        raise ValueError(f"invalid replay in {run}")
    insert(
        db,
        "runs",
        run,
        data["device"],
        m,
        e,
        fold(data["spec"]),
        encode(data["spec"]),
        env["source"],
        manifest["worker"],
        encode(env),
        encode(data["policy"]),
        median(data["block_ms"]),
        max(map(max, checks)),
        data["peak_bytes"],
        data["total_s"],
        digest,
    )
    contexts = {
        r["session_id"]: r["context"] for r in data["sessions"] if r["event"] == "start"
    }
    for r in data["sessions"]:
        if r["event"] == "finish":
            s = r["session_id"]
            insert(
                db,
                "searches",
                run,
                s,
                contexts[s]["family"],
                encode(contexts[s]),
                r.get("status"),
                r.get("stop_reason"),
                r.get("best_config_id"),
                r.get("best_median_ms"),
                encode(r.get("winner_decision")),
            )
    for t in data["observations"]:
        o = t["outcome"]
        ms = o.get("median_ms")
        stationary = (
            o.get("metadata", {})
            .get("sampling", {})
            .get("collection", {})
            .get("stationary")
        )
        eligible = (
            o["status"] == "ok"
            and ms is not None
            and 0 < ms < math.inf
            and not o.get("metadata", {}).get("screen_only")
            and stationary is not False
        )
        insert(
            db,
            "trials",
            run,
            t["session_id"],
            t["family"],
            t["sequence"],
            t["observation_id"],
            t["strategy"],
            t["config_id"],
            t.get("parent_config_id"),
            t.get("coordinate"),
            encode(t.get("coordinate_value")),
            encode(t["metadata"].get("without_axis")),
            encode(t["config"]),
            encode(t["features"]),
            o["status"],
            eligible,
            ms,
            t["elapsed_s"],
            encode(o),
        )
    for winner in data["winners"]:
        if winner["family"] != "mxfp8_self_attention":
            continue
        meta = winner["metadata"]
        for key in ("trials", "projection_screen"):
            for pid, rows in meta.get(key, {}).items():
                plan = int(pid)
                stage, base = "panel", 0
                if key == "projection_screen":
                    stage = "projection_screen"
                elif plan in meta.get("core_trials", []):
                    stage, base = "core", meta["core_base"]
                elif plan in meta.get("projection_finalists", []):
                    stage, base = "projection", meta["projection_base"]
                for j, row in enumerate(rows):
                    timing = row["timing"]
                    insert(
                        db,
                        "attention",
                        run,
                        stage,
                        base,
                        plan,
                        j,
                        row["weight"],
                        timing["median_us"]["A"],
                        timing["median_us"]["B"],
                        encode(row["errors"]),
                        encode(rows[0].get("core_overrides")),
                        encode(timing),
                    )
    for probe in data["contrasts"]:
        values = contrast_times(probe)
        insert(
            db,
            "contrasts",
            run,
            probe["session"],
            probe.get("family"),
            probe.get("group"),
            encode(probe.get("edits")),
            values[0] is not None,
            *values,
            encode(probe.get("records")),
            encode(probe.get("arms")),
            probe.get("error"),
        )


def index(root):
    db = sqlite3.connect(root / "dataset.sqlite")
    try:
        db.executescript(SCHEMA)
        manifests = sorted(root.glob("*/manifest.json"))
        expected = 0
        identity = None
        for path in manifests:
            m = json.loads(path.read_text())
            key = m["source"], m["models"]
            if (identity is not None and identity != key) or path.parent.name != m[
                "device"
            ]:
                raise ValueError(f"mixed sources or model lists at {path}")
            identity = key
            expected += len(m["queue"])
            for f in sorted(path.parent.glob("m*.json.gz")):
                run = str(f.relative_to(root))
                digest = hashlib.sha256(f.read_bytes()).hexdigest()
                previous = db.execute(
                    "SELECT digest FROM runs WHERE run=?", (run,)
                ).fetchone()
                if previous:
                    if previous[0] != digest:
                        raise ValueError(f"changed results for {run}")
                    continue
                with db:
                    add(db, f, m, run, digest)
        stats = {
            table: db.execute("SELECT count(*) FROM " + table).fetchone()[0]
            for table in ("runs", "trials", "attention", "contrasts")
        }
        for key, query in (
            ("models", "count(distinct model) FROM runs"),
            ("eligible", "count(*) FROM trials WHERE eligible"),
            ("grouped", "count(*) FROM trials WHERE strategy='grouped_mutation'"),
            ("valid_contrasts", "count(*) FROM contrasts WHERE valid"),
        ):
            stats[key] = db.execute("SELECT " + query).fetchone()[0]
        stats.update(expected=expected, devices=len(manifests))
        tmp = root / "status.tmp"
        tmp.write_text(encode(stats) + "\n")
        tmp.replace(root / "status.json")
        return stats
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(index(parser.parse_args().root))
