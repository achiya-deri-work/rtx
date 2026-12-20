"""Validate and archive paired sparse speed measurements without training tensors."""

import argparse
import gzip
import json
import statistics
from pathlib import Path

STEPS = {
    "stepcol": ("reference", "columns"),
    "stepscale": ("columns", "scales"),
    "stepdot": ("scales", "dot"),
    "stepfused": ("scales", "fused"),
    "stepwide": ("fused", "wide"),
    "stepcompact": ("wide", "compact"),
    "stepbasewide": ("reference", "wide"),
    "stepall": ("reference", "compact"),
}
ORDERS = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]


def read_run(path, seed, arm, *, fmt="swiglu", steps=1024):
    root = path / f"{arm}{seed}" / fmt
    cfg = json.loads((root / "config.json").read_text())
    end = json.loads((root / "done.json").read_text())
    rows = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    vals = [r for r in rows if "val/bits" in r]
    if not (
        cfg["seed"] == seed
        and cfg["arm"] == fmt
        and cfg.get("execution", "reference") == arm
        and cfg.get("expert_moments", "fp32")
        == ("bf16" if arm == "compact" else "fp32")
        and cfg["steps"] == end["steps"] == vals[-1]["step"] == steps
        and vals[-1]["val/bits"] == end["bits"]
        and vals[-1]["stream"] == end["stream"]
    ):
        raise ValueError(f"Incomplete or mismatched record {root}")
    steady = [r for r in rows if "speed/tok_s" in r and r["step"] > 96]
    summary = {
        "bits": end["bits"],
        "accuracy": end["accuracy"],
        "tok_s": statistics.median(r["speed/tok_s"] for r in steady),
        "peak_gib": max(r.get("memory/allocated_gib", 0) for r in rows),
    }
    return {"config": cfg, "end": end, "summary": summary, "metrics": rows}


def paired_runs(path, seed, *, fmt="swiglu", steps=1024):
    arms = ["wide", "compact"]
    if seed == 841:
        arms.insert(0, "reference")
    records = {a: read_run(path, seed, a, fmt=fmt, steps=steps) for a in arms}

    def signature(r):
        cfg = {
            k: v
            for k, v in r["config"].items()
            if k not in {"device", "execution", "expert_moments"}
        }
        stream = [(v["step"], v["stream"]) for v in r["metrics"] if "val/bits" in v]
        return cfg, stream

    base = signature(records["wide"])
    if any(signature(r) != base for r in records.values()):
        raise ValueError(
            f"Unmatched model, scheduler, corpus, masks or validation on seed {seed}"
        )
    return records


def report(path):
    result = {}
    for name in (*STEPS, "dot", "quantile", "col", "update1"):
        result[name] = json.loads((path / f"{name}.json").read_text())
    check_timings(result, STEPS)
    result["training"] = {seed: paired_runs(path, seed) for seed in (841, 842, 843)}
    for seed, arms in result["training"].items():
        print(seed, {a: r["summary"] for a, r in arms.items()})
    return result


def check_timings(result, comparisons):
    for name, (baseline, candidate) in comparisons.items():
        row = result[name]
        if (
            any(a != b or err > 0.01 for a, b, err in row["checks"])
            or len(row["checks"]) != 8
        ):
            raise ValueError(f"Review loss or gradient parity in {name}")
        arms = row["metadata"]["arms"]
        if (
            sorted(arms) != sorted((baseline, candidate))
            or [g["order"] for g in row["groups"]] != ORDERS
            or any(len(g[k]) != 4 for g in row["groups"] for k in "AB")
            or row["gap_s"] != 4
            or row["repeats"] != 2
        ):
            raise ValueError(f"Unexpected timing protocol in {name}")
        medians = dict(
            zip(arms, (row["summary"]["median_ms"][k] for k in "AB"), strict=True)
        )
        speedup = row["summary"]["speedup_a_over_b"]
        if arms[0] != baseline:
            speedup = 1 / speedup
        print(name, medians, f"{candidate} vs {baseline}", speedup)


def transfer_report(path):
    result = {}
    for fmt in ("bf16", "mxfp8"):
        pairs = {
            "reference-wide": ("reference", "wide"),
            "reference-compact": ("reference", "compact"),
        }
        if fmt == "mxfp8":
            pairs["wide-saved_dot"] = ("wide", "saved_dot")
        timings = {
            name: json.loads((path / f"{fmt}-{name}.json").read_text())
            for name in pairs
        }
        for name, row in timings.items():
            if row["metadata"]["precision"] != fmt:
                raise ValueError(f"Unexpected format in {name}")
        check_timings(timings, pairs)
        runs = paired_runs(path / "final", 841, fmt=fmt, steps=256)
        print(fmt, {a: r["summary"] for a, r in runs.items()})
        result[fmt] = {"timings": timings, "training": runs}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--transfer",
        action="store_true",
        help="Check BF16 and MXFP8 against their own baselines",
    )
    args = p.parse_args()
    data = transfer_report(args.root) if args.transfer else report(args.root)
    args.output.write_bytes(
        gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0)
    )
