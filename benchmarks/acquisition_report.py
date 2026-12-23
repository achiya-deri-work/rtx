"""Descriptive checks for the live training split. No holdout or replay claims."""

import argparse
import json
import sqlite3
from pathlib import Path
from statistics import mean

from .search_learning import write


def report(db):
    db.row_factory = sqlite3.Row
    data = {}
    query = """
    SELECT board,family,count(*) searches,sum(arm='current') controls,
      sum(arm='acquisition' AND NOT EXISTS (SELECT 1 FROM proposals p WHERE p.run=r.run)) no_decisions,
      sum(promoted IS NULL) unpromoted,sum(stop IS NOT NULL) forecast_stops
    FROM runs r GROUP BY board,family
    """
    for row in db.execute(query):
        key = row["board"] + "/" + row["family"]
        data[key] = dict(row)
        data[key].update(accepted=[], transfers=0, rule_trials=0, rule_wins=0)
    # A stop may have logged a proposed config that was never evaluated.
    query = """
    SELECT board,family,p.details,t.elapsed_s,t.wait_s,t.new_jobs,t.rule,t.transfer,t.eligible,t.ms,
           parent.ms parent_ms,parent.eligible parent_ok
    FROM proposals p JOIN runs r USING(run)
    JOIN trials t ON t.run=p.run AND t.seq=p.seq AND t.cid=p.cid
    LEFT JOIN trials parent ON parent.run=t.run AND parent.cid=t.parent AND parent.seq<t.seq
    WHERE p.chosen=1
    """
    for row in db.execute(query):
        d = data[row["board"] + "/" + row["family"]]
        opt = json.loads(row["details"])
        d["accepted"].append(
            (
                abs(opt["seconds"] - row["elapsed_s"]),
                abs(opt["serial"] - row["elapsed_s"]),
                abs(opt["wait"] - row["wait_s"]),
                opt["fresh"] == row["new_jobs"],
                row["eligible"],
            )
        )
        if row["rule"]:
            d["rule_trials"] += 1
            d["transfers"] += int(bool(row["transfer"]))
            if (
                row["parent_ok"]
                and row["eligible"]
                and row["parent_ms"] >= 1.015 * row["ms"]
            ):
                d["rule_wins"] += 1
    for d in data.values():
        rows = d.pop("accepted")
        d["measured_choices"] = len(rows)
        if rows:
            cost, serial, wait, fresh, eligible = zip(*rows, strict=True)
            d.update(
                mae_s=mean(cost),
                serial_mae_s=mean(serial),
                wait_mae_s=mean(wait),
                fresh_count_match=mean(fresh),
                eligible=sum(eligible),
            )
    pairs = []
    for row in db.execute("""
    SELECT a.board,a.model,a.family,a.wall_s policy_s,c.wall_s current_s,
           a.cid=c.cid same_config, CASE WHEN a.cid=c.cid THEN 1.0 ELSE c.ms/a.ms END search_ratio
    FROM (SELECT * FROM runs JOIN trials USING(run) WHERE cid=promoted AND eligible AND at_s<=seconds) a
    JOIN (SELECT * FROM runs JOIN trials USING(run) WHERE cid=promoted AND eligible AND at_s<=seconds) c
    USING(board,model,family,seconds,source,manifest)
    WHERE a.arm='acquisition' AND c.arm='current'
    """):
        pairs.append(dict(row))
    return {"by_device_family": data, "screening_pairs": pairs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    with sqlite3.connect(
        (root / "acquisition.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        result = report(db)
    write(root / "diagnostics.json", result)
    for d in result["by_device_family"].values():
        print(d)
