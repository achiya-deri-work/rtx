"""Mine effective pair/triple moves from complete, mirrored factorial replays."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from .reverse_ablation import (
    ACCEPT_SPEEDUP,
    STRONG_SPEEDUP,
    clears,
    leaves,
    routing_fields,
    score,
)


def read_passes(result):
    plan = result["plan"]
    keys = set(plan["configs"])
    order = [r["cid"] for r in result["records"]]
    n = len(keys)
    if len(order) != 2 * n or order != order[::-1] or set(order[:n]) != keys:
        raise ValueError("missing or unbalanced replay")
    passes = []
    for start in (0, n):
        times = {}
        for r in result["records"][start : start + n]:
            ms = r["outcome"].get("median_ms")
            if (
                not r["eligible"]
                or r["outcome"]["status"] != "ok"
                or not ms
                or not 0 < ms < math.inf
            ):
                raise ValueError("invalid timing")
            times[r["cid"]] = ms
        passes.append(times)
    return passes


def mine(plan, passes):
    ids = plan["ids"]
    if len(ids) not in (4, 8) or len(ids) != 2 ** len(plan["edits"]):
        raise ValueError("expected two or three edits")
    for mask, full in enumerate(ids):
        size = mask.bit_count()
        if not full or size < 2:
            continue
        subset = [v for i, v in enumerate(ids) if i & mask == i]
        if full in subset[:-1]:
            continue
        # Check all cheaper moves in this cube too. A pair can look strong
        # beside its own singles while a different single does the same job.
        simpler = {v for i, v in enumerate(ids) if v and i.bit_count() < size}
        if full in simpler:
            continue
        local = score({"ids": subset}, passes)
        gains = [min(t[k] for k in simpler) / t[full] for t in passes]
        before, after = (plan["configs"][k] for k in (ids[0], full))
        if "metadata_backend" in before:
            old, new = routing_fields(before), routing_fields(after)
        else:
            old, new = dict(leaves(before)), dict(leaves(after))
        delta = {
            k: [old.get(k), new.get(k)]
            for k in sorted(old.keys() | new.keys())
            if old.get(k) != new.get(k)
        }
        anchor = plan.get("extra", {}).get("local_winner")
        anchor_gains = [t[anchor] / t[full] for t in passes] if anchor else []
        yield {
            "vs_local": anchor_gains,
            "mask": mask,
            "component_count": size,
            "complete": local["complete"],
            "edits": [e for i, e in enumerate(plan["edits"]) if mask & (1 << i)],
            "changes": delta,
            "parent": local["parent"],
            "subset": local["passes"],
            "vs_simpler": gains,
            "interaction_ms": local["interaction_ms"],
            "vs_best": min(local["ms"].values()) / local["ms"][full],
            "strict": clears(local["complete"], gains, anchor_gains),
            "strong": clears(
                local["complete"], gains, anchor_gains, threshold=STRONG_SPEEDUP
            ),
        }


def rule_key(row):
    # An identical field transition reached in reverse edit order is one rule.
    return json.dumps(
        [row["source"], row["gpu"], row["family"], dict(row["edits"]), row["changes"]],
        sort_keys=True,
        separators=(",", ":"),
    )


def confirmed(rows, field="strict"):
    return len({r["seed"] for r in rows}) >= 2 and all(r[field] for r in rows)


def summarize(roots):
    rows = []
    invalid = []
    grouped = defaultdict(list)
    for root in roots:
        cases = json.loads((root / "cases.json").read_text())
        for path in sorted(root.glob("case-*-*.json")):
            _, idx, seed = path.stem.split("-")
            c = cases[int(idx)]
            result = json.loads(path.read_text())
            if result.get("invalid"):
                invalid.append([str(path), result["invalid"]])
                continue
            plan = result["plan"]
            if (
                result["seed"] != int(seed)
                or result["env"]["source"] != c["source"]
                or plan["ids"][0] != c["parent"]
                or plan["ids"][-1] != c["winner"]
            ):
                raise ValueError(f"manifest mismatch {path}")
            for item in mine(plan, read_passes(result)):
                row = {
                    **item,
                    "model": c["model"],
                    "family": c["family"],
                    "method": c["method"],
                    "file": str(path),
                    "session": c["session"],
                    "seed": int(seed),
                    "workload": c["context"]["workload"],
                    "gpu": result["env"]["uuid"],
                    "source": c["source"],
                }
                rows.append(row)
                grouped[rule_key(row)].append(row)
    ranks = []
    for values in grouped.values():
        # A repeated budget, mirrored timing or random seed is not a new shape.
        shapes = defaultdict(list)
        for r in values:
            shapes[json.dumps(r["workload"], sort_keys=True)].append(r)
        ranks.append(
            {
                "family": values[0]["family"],
                "edits": values[0]["edits"],
                "changes": values[0]["changes"],
                "gpu": values[0]["gpu"],
                "source": values[0]["source"],
                "local_controls": sum(bool(r["vs_local"]) for r in values),
                "worst_vs_local": min(
                    (g for r in values for g in r["vs_local"]), default=None
                ),
                "shapes": len(shapes),
                "strict_shapes": sum(
                    all(r["strict"] for r in v) for v in shapes.values()
                ),
                "repeated_shapes": sum(confirmed(v) for v in shapes.values()),
                "strong_shapes": sum(confirmed(v, "strong") for v in shapes.values()),
                "worst": min(min(r["vs_simpler"] + r["vs_local"]) for r in values),
                "median": median(
                    median(median(r["vs_simpler"]) for r in v) for v in shapes.values()
                ),
                "models": sorted({r["model"] for r in values}),
            }
        )
    ranks.sort(
        key=lambda r: (
            r["strong_shapes"],
            r["repeated_shapes"],
            r["strict_shapes"],
            r["worst"],
        ),
        reverse=True,
    )
    return {
        "threshold": ACCEPT_SPEEDUP,
        "strong_threshold": STRONG_SPEEDUP,
        "ranked": ranks,
        "records": rows,
        "invalid": invalid,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    print(json.dumps(summarize(parser.parse_args().roots), indent=2, allow_nan=False))
