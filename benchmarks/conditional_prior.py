"""Train the FFN proposal counts on train only. Evaluate on disjoint folds."""

import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from rtx.autotune._conditional import estimate, keys, priority
from rtx.autotune._hierarchy import backend

from .analyze_interactions import controlled


def path(family, raw):
    c = SimpleNamespace(**raw)
    if "prepared" in raw:
        c.prepared = SimpleNamespace(**raw["prepared"])
    return backend(family, c)


def observations(db, fold):
    db.row_factory = sqlite3.Row
    for r in db.execute(
        """SELECT m.family,m.parent_config,m.config,m.coordinate,m.speedup,s.context
        FROM mutation_examples m JOIN searches s USING(run,session)
        WHERE m.strategy='grouped_mutation' AND m.fold=?""",
        (fold,),
    ):
        f = r["family"]
        b = path(f, json.loads(r["parent_config"]))
        if b != path(f, json.loads(r["config"])):
            continue
        yield (
            (f, b, json.loads(r["context"])["workload"], r["coordinate"]),
            r["speedup"],
        )


def train(db):
    table = defaultdict(lambda: [0] * 5)
    for x, s in observations(db, "train"):
        for k in keys(*x):
            t = table[k]
            t[0] += 1
            t[1] += s >= 1.015
            t[2] += s < 1 / 1.015
    for r in db.execute("""SELECT c.*,s.context FROM contrasts c JOIN searches s USING(run,session)
        JOIN runs r USING(run) WHERE c.valid AND r.fold='train'"""):
        paths = {path(r["family"], a["config"]) for a in json.loads(r["arms"])}
        if len(paths) != 1:
            continue
        win = min(controlled(r)["passes"]) >= 1.015
        for k in keys(
            r["family"],
            paths.pop(),
            json.loads(r["context"])["workload"],
            r["mutation"],
        ):
            table[k][3] += 1
            table[k][4] += win
    return dict(table)


def evaluate(db, table, fold):
    rows = list(observations(db, fold))

    def summary(items):
        return {
            "trials": len(items),
            "wins": sum(s >= 1.015 for x, s in items),
            "losses": sum(s < 1 / 1.015 for x, s in items),
        }

    ranked = sorted(rows, key=lambda r: priority(table, *r[0]), reverse=True)
    return {
        "all": summary(rows),
        "top_quarter": summary(ranked[: len(rows) // 4]),
        "brier": sum((estimate(table, *x)[0] - (s >= 1.015)) ** 2 for x, s in rows)
        / max(1, len(rows)),
        "family_brier": sum(
            (estimate(table, *x[:-1], "")[0] - (s >= 1.015)) ** 2 for x, s in rows
        )
        / max(1, len(rows)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        table = train(db)
        data = (
            json.dumps(table, sort_keys=True, indent=None, separators=(",", ":")) + "\n"
        ).encode()
        args.output.write_bytes(data)
        print(hashlib.sha256(data).hexdigest())
        for fold in ("train", "validation", "test"):
            print(fold, evaluate(db, table, fold))


if __name__ == "__main__":
    main()
