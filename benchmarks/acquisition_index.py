"""Index immutable acquisition runs, keeping all trials and unmeasured proposals separate."""

import argparse
import gzip
import hashlib
import json
import os
import sqlite3
from pathlib import Path

from .acquisition_cohort import geometries, task_name
from .index_interactions import fold

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
 run TEXT PRIMARY KEY, digest TEXT, board TEXT, model INTEGER, family TEXT, arm TEXT,
 seconds REAL, wall_s REAL, promoted TEXT, stop TEXT, source TEXT, manifest TEXT);
CREATE TABLE IF NOT EXISTS trials(
 run TEXT, seq INTEGER, cid TEXT, parent TEXT, strategy TEXT, at_s REAL, status TEXT,
 eligible INTEGER, ms REAL, wait_s REAL, elapsed_s REAL, rule TEXT, transfer INTEGER,
 probe TEXT, new_jobs INTEGER, ready INTEGER, pending INTEGER, jobs TEXT, config TEXT,
 PRIMARY KEY(run,seq));
CREATE TABLE IF NOT EXISTS trial_timing(
 run TEXT, seq INTEGER, screen_only INTEGER, timings_ms TEXT, metadata TEXT,
 PRIMARY KEY(run,seq));
CREATE TABLE IF NOT EXISTS exports(
 run TEXT, idx INTEGER, symbol TEXT, submitted REAL, started REAL, ended REAL,
 builds INTEGER, prefetch INTEGER, used INTEGER, cancelled INTEGER, PRIMARY KEY(run,idx));
CREATE TABLE IF NOT EXISTS proposals(
 run TEXT, decision INTEGER, seq INTEGER, cid TEXT, chosen INTEGER, details TEXT,
 PRIMARY KEY(run,decision,cid));
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(r, board, t, entry, manifest, models):
    if (
        r["task"] != t
        or r["board"] != board
        or r["model"] != entry["index"]
        or r["arm"] != t["arm"]
        or r["family"] != t["family"]
        or r["spec"] != entry["spec"]
        or r["context"]["workload"] != geometries(entry["spec"])[t["family"]]
        or r["manifest_hash"] != manifest
        or r["model_hashes"] != models
        or {entry["split"], r["split"], fold(entry["spec"])} != {"train"}
    ):
        raise ValueError("manifest or split mismatch")
    jobs = r["jobs"]
    if (
        r["errors"]
        or r["strategy_errors"]
        or not r["records"]
        or len(r["records"]) != len(r["prepares"])
        or len(jobs) != r["stats"]["submitted"]
        or any(j["index"] != i or j.get("failed") for i, j in enumerate(jobs))
    ):
        raise ValueError("incomplete telemetry")
    for p in r["prepares"]:
        if any(
            i < 0 or i >= len(jobs) or not jobs[i]["used"] or jobs[i]["cancelled"]
            for i in p["jobs"]
        ):
            raise ValueError("missing required job")


def insert(db, key, sha, r):
    db.execute(
        "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            key,
            sha,
            r["board"],
            r["model"],
            r["family"],
            r["arm"],
            r["seconds"],
            r["wall_s"],
            r["promoted"],
            r.get("advisor_stop"),
            r["env"]["source"],
            r["manifest_hash"],
        ),
    )
    for i, (t, p) in enumerate(zip(r["records"], r["prepares"], strict=True)):
        db.execute(
            "INSERT INTO trials VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                i,
                t["cid"],
                t["parent"],
                t["strategy"],
                t["at"],
                t["status"],
                t["eligible"],
                t["ms"],
                t["wait_s"],
                t["elapsed_s"],
                t["rule"],
                t["transfer"],
                t["probe"],
                p["new"],
                p["ready"],
                p["pending"],
                json.dumps(p["jobs"]),
                json.dumps(t["config"]),
            ),
        )
        if "timing" in t:
            db.execute(
                "INSERT INTO trial_timing VALUES(?,?,?,?,?)",
                (key, i, t["screen_only"], json.dumps(t["timings_ms"]), json.dumps(t["timing"])),
            )
    for j in r["jobs"]:
        db.execute(
            "INSERT INTO exports VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                j["index"],
                j["symbol"],
                j["submitted"],
                j.get("start"),
                j.get("end"),
                j.get("counts", {}).get("builds", 0),
                j["prefetch"],
                j["used"],
                j["cancelled"],
            ),
        )
    for i, d in enumerate(r.get("decisions", [])):
        for o in d["options"]:
            db.execute(
                "INSERT INTO proposals VALUES(?,?,?,?,?,?)",
                (key, i, d["trial"], o["cid"], o["cid"] == d["chosen"], json.dumps(o)),
            )


def index(root):
    plan = json.loads((root / "plan.json").read_text())
    manifest = digest(root / "plan.json")
    models = {p.name: digest(p) for p in root.glob("*_model.json")}
    db = sqlite3.connect(root / "acquisition.sqlite")
    db.executescript(SCHEMA)
    status = {}
    try:
        for board, tasks in plan["tasks"].items():
            for t in tasks:
                key = board + "/" + task_name(t) + ".json.gz"
                path = root / key
                if not path.exists():
                    continue
                sha = digest(path)
                prior = db.execute(
                    "SELECT digest,manifest FROM runs WHERE run=?", (key,)
                ).fetchone()
                if prior:
                    if prior != (sha, manifest):
                        raise ValueError("changed archive " + key)
                    continue
                with gzip.open(path, "rt") as fp:
                    r = json.load(fp)
                validate(r, board, t, plan["models"][t["index"]], manifest, models)
                with db:
                    insert(db, key, sha, r)
            cursor = db.execute(
                """SELECT count(distinct run) AS completed,count(*) AS trials,
            coalesce(sum(eligible),0) AS eligible,count(rule) AS rule_trials,
            count(probe) AS dense_probes,round(coalesce(sum(wait_s),0),2) AS wait_s
            FROM runs JOIN trials USING(run) WHERE board=?""",
                (board,),
            )
            status[board] = {
                **dict(
                    zip(
                        (d[0] for d in cursor.description),
                        cursor.fetchone(),
                        strict=True,
                    )
                ),
                "planned": len(tasks),
            }
    finally:
        db.close()
    tmp = root / f"status-{os.getpid()}.tmp"
    tmp.write_text(json.dumps(status, indent=2) + "\n")
    tmp.replace(root / "status.json")
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(index(p.parse_args().root))
