"""Build a replay manifest for newly indexed runs in an append-only cohort."""

import argparse
import itertools
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .reverse_ablation import expert_chains, propose


def delta(db, previous):
    old = dict(previous.execute("SELECT run,digest FROM runs"))
    current = dict(db.execute("SELECT run,digest FROM runs"))
    if not old.items() <= current.items():
        raise ValueError("previous runs changed or disappeared")
    added = current.keys() - old.keys()
    cases = []
    seen = set()
    buckets = defaultdict(list)
    for c in itertools.chain(propose(db), expert_chains(db)):
        if c["run"] not in added:
            continue
        identity = (
            c["source"],
            c["family"],
            json.dumps(c["context"]["workload"], sort_keys=True),
            c["parent"],
            c["winner"],
            c.get("local_winner"),
        )
        if identity in seen:
            continue
        seen.add(identity)
        # Cover different workloads before spending more trials on one shape.
        buckets[c["method"], c["family"], c["model"]].append(c)
    for group in itertools.zip_longest(*buckets.values()):
        cases.extend(c for c in group if c)
    return cases


def build(index, baseline, output):
    output.mkdir(parents=True, exist_ok=True)
    target = output / "source.sqlite"
    if not target.exists():
        with (
            closing(
                sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)
            ) as live,
            closing(sqlite3.connect(target)) as snapshot,
        ):
            live.backup(snapshot)
    with (
        closing(
            sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db,
        closing(
            sqlite3.connect(baseline.resolve().as_uri() + "?mode=ro", uri=True)
        ) as previous,
    ):
        cases = delta(db, previous)
    with (output / "cases.json").open("x") as f:
        json.dump(cases, f)
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cases = build(args.index, args.baseline, args.output)
    print(len(cases), Counter(c["method"] for c in cases))
