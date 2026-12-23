"""Retest promising flat routing pairs on different shapes against local winners."""

import argparse
import itertools
import json
import sqlite3
from pathlib import Path

from .rank_mutations import summarize
from .reverse_ablation import ACCEPT_SPEEDUP, ROUTE, cube


def transfer_cases(db, results, limit=4):
    from rtx.autotune.interactions import apply_group
    from rtx.autotune.routing import RoutingKernelConfig, make_routing_adapter

    db.row_factory = sqlite3.Row
    buckets = []
    for rule in results["ranked"]:
        if (
            rule["family"] != ROUTE
            or rule["worst"] < ACCEPT_SPEEDUP
            or not rule["repeated_shapes"]
        ):
            continue
        support = [
            r
            for r in results["records"]
            if r["family"] == ROUTE
            and r["gpu"] == rule["gpu"]
            and r["source"] == rule["source"]
            and r["complete"]
            and dict(r["edits"]) == dict(rule["edits"])
            and r["changes"] == rule["changes"]
        ]
        if not any(
            len({q["seed"] for q in support if q["session"] == r["session"]}) >= 2
            for r in support
        ):
            continue
        edits = rule["edits"]
        if set(dict(edits)) != set(rule["changes"]) or any(
            v[0] is None for v in rule["changes"].values()
        ):
            continue
        seen = [r["workload"] for r in support]
        targets = []
        for s in db.execute("""SELECT s.*, r.spec,r.device,r.model,r.effort,r.source,t.config FROM searches s
            JOIN runs r USING(run) JOIN trials t USING(run,session,family)
            WHERE r.fold='train' AND r.device LIKE '5090-%' AND s.family='balanced_routing'
            AND s.winner=t.config_id AND t.eligible AND r.effort IN ('thorough','extensive')
            ORDER BY r.effort, r.device DESC, r.model, s.session"""):
            ctx = json.loads(s["context"])
            w = ctx["workload"]
            if (
                s["source"] != rule["source"]
                or s["model"] in rule["models"]
                or w in seen
            ):
                continue
            a = make_routing_adapter(
                w["m"],
                w["n"],
                w["k"],
                None,
                initial=RoutingKernelConfig.from_dict(ctx["tags"]["initial"]),
                **{
                    k: w[k]
                    for k in ("sinkhorn_iterations", "dual_iterations", "repair_rounds")
                },
            )
            anchor = a.deserialize(json.loads(s["config"]))
            base = apply_group(
                a, anchor, [(k, rule["changes"][k][0]) for k, _ in edits]
            )
            target = apply_group(a, base, edits)
            if a.config_id(target) == s["winner"]:
                continue
            c = {
                k: s[k]
                for k in (
                    "family",
                    "run",
                    "device",
                    "model",
                    "session",
                    "effort",
                    "source",
                )
            }
            c.update(
                context=ctx,
                spec=json.loads(s["spec"]),
                method="routing_transfer",
                group="+".join(dict(edits)),
                parent=a.config_id(base),
                base=a.serialize(base),
                winner=a.config_id(target),
                local_winner=s["winner"],
                anchor=json.loads(s["config"]),
                edits=dict(edits),
                donors=sorted({x["session"] for x in support}),
            )
            try:
                plan, _ = cube(a, c)
            except ValueError:
                continue
            if None in plan["ids"] or len(set(plan["ids"])) != 2 ** len(edits):
                continue
            seen.append(w)
            targets.append(c)
            if len(targets) >= limit:
                break
        buckets.append(targets)
    return [case for row in itertools.zip_longest(*buckets) for case in row if case]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    db = sqlite3.connect((root / "source.sqlite").as_uri() + "?mode=ro", uri=True)
    cases = transfer_cases(db, summarize([root]))
    (root / "transfer").mkdir(exist_ok=True)
    with (root / "transfer/cases.json").open("x") as f:
        json.dump(cases, f)
    for i, c in enumerate(cases):
        print(i, c["model"], c["group"], c["context"]["workload"]["m"])
