"""Opt-in proposal library built from independent, mirrored mutation replays."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rtx.autotune._opening_moves import applicable, flatten, transition

from .rank_mutations import confirmed, rule_key
from .search_learning import EXPERT, ROUTE, write


def library(summary):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in summary["records"]:
        grouped[rule_key(row)][json.dumps(row["workload"], sort_keys=True)].append(row)
    rules = []
    for key, shapes in sorted(grouped.items()):
        positive = [json.loads(k) for k, v in shapes.items() if confirmed(v)]
        if not positive:
            continue
        source, gpu, family, edits, changes = json.loads(key)
        if (
            family not in (EXPERT, ROUTE)
            or len(edits) not in (2, 3)
            or len(changes) < 2
        ):
            raise ValueError("unexpected confirmed transition")
        rules.append(
            {
                "id": hashlib.sha256(key.encode()).hexdigest()[:16],
                "board": hashlib.sha256(gpu.encode()).hexdigest()[:16],
                "source": source,
                "family": family,
                "edits": edits,
                "changes": changes,
                "positive": positive,
                "attempted": len(shapes),
                "strong": sum(confirmed(v, "strong") for v in shapes.values()),
            }
        )
    return sorted(rules, key=lambda r: (-len(r["positive"]), -r["strong"], r["id"]))


__all__ = ["applicable", "library", "propose"]


def propose(adapter, parents, rules, seen, limit=4):
    from rtx.autotune.core import Proposal

    excluded = set(seen)
    matches = []
    for p in parents:
        raw = adapter.serialize(p.config)
        fields = flatten(adapter.context.family, raw)
        for score, rule in rules:
            c = transition(adapter, raw, fields, rule)
            if c is None:
                continue
            cid = adapter.config_id(c)
            if cid in excluded:
                continue
            excluded.add(cid)
            multi, local, negative_distance, _, _ = score
            matches.append(
                (
                    score,
                    Proposal(
                        c,
                        "verified",
                        p.config_id,
                        coordinate=rule["id"],
                        coordinate_value=rule["edits"],
                        metadata={
                            "rule": rule["id"],
                            "multi_shape": multi,
                            "transfer": not local,
                            "distance": -negative_distance,
                        },
                    ),
                )
            )
    return [p for _, p in sorted(matches, key=lambda x: x[0], reverse=True)[:limit]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rules = library(json.loads(args.summary.read_text()))
    write(args.output, rules)
    print(len(rules), sum(len(r["positive"]) >= 2 for r in rules))
