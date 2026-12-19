"""Audit completed four-arm byte runs and report matched convergence and speed."""

import argparse
import gzip
import json
import math
import statistics as st
from pathlib import Path


def compare(rows):
    by_seed = {}
    recipe = None
    for row in rows:
        meta = row["meta"]
        common = {k: v for k, v in meta.items() if k != "seed"}
        if recipe is None:
            recipe = common
        if common != recipe:
            raise ValueError("recipe, validation, corpus or source mismatch")
        if len(row["history"]) != meta["steps"] or row["curve"][-1]["step"] != meta["steps"]:
            raise ValueError("incomplete training")
        if not all(math.isfinite(v) for step in row["history"] for v in step):
            raise ValueError("nonfinite history")
        if any(t <= 0 for _, _, t in row["history"]):
            raise ValueError("nonpositive step time")
        if row["curve"][-1]["digest"] != row["stream"]:
            raise ValueError("terminal stream digest mismatch")
        arms = by_seed.setdefault(meta["seed"], {})
        if row["arm"] in arms:
            raise ValueError("duplicate seed and arm")
        arms[row["arm"]] = row
    if not by_seed:
        raise ValueError("empty comparison")
    policies = ("fa2", "triton", "cute", "gain")
    for arms in by_seed.values():
        if set(arms) != set(policies):
            raise ValueError("incomplete arm set")
        identities = {
            (
                r["initial"],
                r["parameters"],
                r["stream"],
                r["targets"],
                r["gpu"],
                tuple(
                    (v["step"], v["digest"], v["native"]["targets"], v["common"]["targets"])
                    for v in r["curve"]
                ),
            )
            for r in arms.values()
        }
        if len(identities) != 1:
            raise ValueError("different initialization, device, training packs or validation target counts")
        if len({r["curve"][0]["common"]["bits"] for r in arms.values()}) != 1:
            raise ValueError("initial BF16 scores differ")
        for r in arms.values():
            for score in ("native", "common"):
                if not math.isfinite(r[score]["bits"]) or r[score]["targets"] <= 0:
                    raise ValueError("invalid validation")
    result = {}
    for name in policies:
        details = []
        for seed, arms in sorted(by_seed.items()):
            r, base = arms[name], arms["fa2"]
            warm = min(32, len(r["history"]) // 4)
            times = [v[2] for v in r["history"][warm:]]
            baseline = [v[2] for v in base["history"][warm:]]
            ratios = [a / b for a, b in zip(baseline, times, strict=True)]
            details.append(
                {
                    "seed": seed,
                    "native": r["native"]["bits"],
                    "common": r["common"]["bits"],
                    "native_delta": r["native"]["bits"] - base["native"]["bits"],
                    "common_delta": r["common"]["bits"] - base["common"]["bits"],
                    "accuracy": r["native"]["accuracy"],
                    "step_ms": st.median(times),
                    "p95_ms": st.quantiles(times, n=100)[94],
                    "p99_ms": st.quantiles(times, n=100)[98],
                    "tokens_s": meta["tokens"] * 1000 / st.median(times),
                    "speedup": st.median(ratios),
                    "clip_fraction": st.mean(v[1] > 1.0 for v in r["history"]),
                }
            )
        result[name] = {
            "seeds": details,
            **{k: st.mean(t[k] for t in details) for k in details[0] if k != "seed"},
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--tasks", nargs="+", default=["bidi", "causal", "causal_gqa"])
    args = p.parse_args()
    results = {}
    lines = [
        "# Packed byte training with CuTe attention",
        "",
        "The native and shared FA2 evaluations use identical held-out targets. Lower bits per target is better. Deltas subtract FA2 training. Token rates use the median optimizer step after warmup and exclude input staging and validation.",
        "",
        "| Task | Arm | Native bits | Δ native | FA2 rescore | Δ rescore | Accuracy | M tokens/s | Speed vs FA2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task in args.tasks:
        rows = []
        for seed in args.seeds:
            folder = args.root / f"{task}-{seed}"
            info = json.loads((folder / "complete.json").read_text())
            records = json.loads((folder / "metrics.json").read_text())
            for r in records:
                if (r["meta"]["task"], r["meta"]["seed"], r["stream"]) != (task, seed, info["stream"]):
                    raise ValueError(f"identity mismatch at {folder}")
                if not (folder / (r["arm"] + ".pt")).is_file():
                    raise ValueError("missing checkpoint")
            rows.extend(records)
        results[task] = compare(rows)
        for arm, s in results[task].items():
            lines.append(
                f"| {task} | {arm} | {s['native']:.5f} | {s['native_delta']:+.5f} | {s['common']:.5f} | {s['common_delta']:+.5f} | {s['accuracy']:.3%} | {s['tokens_s'] / 1e6:.3f} | {s['speedup']:.3f}× |"
            )
        (args.root / f"{task}.json.gz").write_bytes(
            gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0)
        )
    (args.root / "comparison.json").write_text(json.dumps(results, allow_nan=False, indent=2))
    (args.root / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
