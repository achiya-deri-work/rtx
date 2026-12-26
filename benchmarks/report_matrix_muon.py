"""Recompute the full-update scorecard from the paired decoder measurements."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median

from . import profile_matrix_muon as run
from .profile_eden_factorial import BATCH, ORDERS, summary
from .report_eden_matrix import write


def audit(data):
    name, mode, seed = data["architecture"], data["mode"], data["seed"]
    args = run.matrix.parameters(Path("."), name, "muon", mode)
    ref = run.control(name, mode, seed)
    if (
        data["model"] != args.model_spec
        or data["recipe_id"] != args.recipe_id
        or data["reverse"] != (seed == 712)
        or data["batch"] != BATCH
        or tuple(data["orders"]) != ORDERS
        or any(
            data["control"][k] != ref[k]
            for k in ("params", "init_hash", "tokens_hash", "torch", "device", "steps")
        )
    ):
        raise ValueError("Changed controls")
    for src in (run.__file__, run.grouped.__file__, run.paired.__file__):
        if data["hashes"][Path(src).name] != sha256(Path(src).read_bytes()).hexdigest():
            raise ValueError("Changed source " + src)
    timed = 13 + BATCH * sum(len(group) // 2 for group in ORDERS)
    if (
        data["verified_steps"]
        != [10, 13, timed, *range(timed + 18, args.steps, 64), args.steps]
        or data["scores"]["stock"] != data["scores"]["grouped"]
        or any(len(data[k]) != 64 for k in ("rng", "final_state", "board_hash"))
    ):
        raise ValueError("Missing state or held-out parity")
    samples = data["samples"]
    expected = [
        (name, i, j, run.paired.LABELS[int(ch == "B") ^ data["reverse"]])
        for i, order in enumerate(ORDERS)
        for j, ch in enumerate(order)
    ]
    if expected != [
        (x["case"], x["group"], x["slot"], x["opt"]) for x in samples
    ] or any(not (math.isfinite(x["ms"]) and x["ms"] > 0) for x in samples):
        raise ValueError("Invalid timing samples")
    table = data["tables"][name]

    def med(label, g):
        return median(x["ms"] for x in samples if x["group"] == g and x["opt"] == label)

    ratios = [med("stock", g) / med("grouped", g) for g in range(len(ORDERS))]
    speedup = 1 / median(1 / x for x in ratios)
    if table["steps"] != timed or table["groups"] != ratios or speedup != table["gain"]:
        raise ValueError("Wrong paired result")
    result = {
        "model": name,
        "seed": seed,
        "precision": {"fixed": "NVFP4", "mx": "MXFP8"}[mode],
        "replay": data["replay"],
        "tokens": args.batch * args.seq,
        "speedup": speedup,
        "wins": sum(x > 1 for x in ratios),
        "worst": min(ratios),
        "best": max(ratios),
    }
    for label in run.paired.LABELS:
        stats = summary([x["ms"] for x in samples if x["opt"] == label])
        if stats != table[label]:
            raise ValueError("Wrong latency percentiles")
        result.update({f"{label}_{k}_ms": v for k, v in stats.items()})
        result[label + "_ktps"] = result["tokens"] / stats["p50"]
        result[label + "_optimizer_ms"] = data["phases"][label]["gpu"]["adamw"]
        result[label + "_setup_s"] = data["setup"][label]["first_ten_s"]
        result[label + "_peak_mib"] = data["setup"][label]["peak_increment"] / 2**20
    result["pooled"] = result["stock_p50_ms"] / result["grouped_p50_ms"]
    for key, values in data["scores"]["grouped"].items():
        result.update({key + "_" + k: v for k, v in values.items()})
    result["state_hash"] = data["final_state"]
    return result


def report(root):
    rows = []
    for path in sorted(root.glob("*.json")):
        rec = json.loads(path.read_text())
        row = audit(rec)
        rows.append({"source": path.name, **row})
        print(
            path.name,
            round(row["speedup"], 4),
            row["wins"],
            round(row["stock_optimizer_ms"] - row["grouped_optimizer_ms"], 3),
        )
    if not rows:
        raise ValueError("No measurements")
    write(root, "summary", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
