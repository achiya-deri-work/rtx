"""Check matched trajectory identities, then export paired seed and learning curves."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from . import match_tail_scale as match
from . import train_nvfp4_tail as job


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def endpoint(run):
    row = run["records"][-1]
    late = run["records"][-3:]
    midpoint = run["records"][len(run["records"]) // 2]
    return {
        "loss": row["native"]["loss"],
        "accuracy": row["native"]["accuracy"],
        "common": row["common"]["loss"],
        "late": mean(t["native"]["loss"] for t in late),
        "late_common": mean(t["common"]["loss"] for t in late),
        f"loss{midpoint['step']}": midpoint["native"]["loss"],
        "peak_mib": run["peak"] / 2**20,
        "final_rms": row["rms_max"][-1][-1][0],
        "initial_rms": run["records"][0]["rms_max"][-1][-1][0],
        "clip": mean(t["clip_rate"] for t in run["records"][1:]),
        "max_norm": max(t["max_norm"] for t in run["records"][1:]),
    }


def report(root, names, seeds):
    pairs = []
    trajectory = []
    stats = []
    src = job.source()
    reference = None
    for seed in seeds:
        baseline = None
        for name in names:
            path = root / f"{name}-{seed}.json"
            r = json.loads(path.read_text())
            p = (job.POLICIES | match.ARMS)[name]
            if name in match.ARMS:
                c = r["calibration"]
                if (
                    c["source"] != match.source()
                    or len(c["rms"]) != 2 * r["depth"]
                    or max(abs(v / c["target"] - 1) for v in c["rms"]) > 0.001
                ):
                    raise ValueError("Invalid gain fit")
            if (r["name"], r["seed"], r["policy"], r["source"]) != (
                name,
                seed,
                asdict(p),
                src,
            ):
                raise ValueError(("Identity mismatch", path))
            if baseline is None:
                if name != "pre":
                    raise ValueError("Expected prenorm reference first")
                baseline = r
            if reference is None:
                reference = r
            for k in (
                "steps",
                "depth",
                "warm",
                "lr",
                "start",
                "tokens",
                "heldout",
                "torch",
            ):
                if r[k] != reference[k]:
                    raise ValueError(("Unmatched", k, path))
            if r["rng"] != baseline["rng"]:
                raise ValueError(("Unmatched backward RNG", path))
            if r["board"] != baseline["board"] or r["sigma"] != p.sigma(r["depth"]):
                raise ValueError(("Board or sigma mismatch", path))
            if p.output == "standard" and r["matrices"] != baseline["matrices"]:
                raise ValueError(("Unpaired model initialization", path))
            if p.branch == "pre" and p.output == "standard":
                if r["init"] != baseline["init"]:
                    raise ValueError(("Wrong initial weights", path))
                if (
                    not p.fp32
                    and r["records"][0]["common"] != baseline["records"][0]["common"]
                ):
                    raise ValueError(("Changed common endpoint", path))
                if (
                    p.tail
                    and r["records"][0]["native"] == baseline["records"][0]["native"]
                ):
                    raise ValueError(("No initial intervention", path))
            rows = r["records"]
            if [t["step"] for t in rows] != list(range(0, r["steps"] + 1, 100)):
                raise ValueError("Incomplete trajectory")
            final = endpoint(r)
            ref = endpoint(baseline)
            pairs.append(
                {
                    "arm": name,
                    "seed": seed,
                    **final,
                    **{
                        "delta_" + k: final[k] - ref[k]
                        for k in ("loss", "late", "common", "accuracy", "late_common")
                    },
                }
            )
            for row in rows:
                s = row["step"]
                if row["lr"] != job.lr(max(1, s), r["warm"]):
                    raise ValueError("Invalid LR")
                trajectory.append(
                    {
                        "arm": name,
                        "seed": seed,
                        "step": s,
                        **row["native"],
                        "common": row["common"]["loss"],
                        **{
                            k: row.get(k)
                            for k in (
                                "lr",
                                "train_loss",
                                "train_acc",
                                "grad_norm",
                                "max_norm",
                                "clip_rate",
                            )
                        },
                    }
                )
                for i, block in enumerate(row["rms_max"]):
                    layers = {"arm": name, "seed": seed, "step": s, "layer": i + 1}
                    for tag, (rms, peak) in zip(
                        ("att", "ffn", "residual"), block, strict=True
                    ):
                        layers[tag + "_rms"] = rms
                        layers[tag + "_amax"] = peak
                    for j, tag in enumerate(("att", "ffn")):
                        g = row["gains"][i * 2 + j] if "gains" in row else [None] * 4
                        for key, value in zip(
                            ("min", "median", "max", "rms"), g, strict=True
                        ):
                            layers[tag + "_gain_" + key] = value
                    stats.append(layers)
    summary = []
    for name in names:
        vals = [r for r in pairs if r["arm"] == name]
        row = {
            "arm": name,
            "n": len(vals),
            **{k: mean(r[k] for r in vals) for k in list(vals[0])[2:]},
        }
        row["wins"] = sum(v["delta_late"] < 0 for v in vals)
        summary.append(row)
    write(root / "paired.csv", pairs)
    write(root / "trajectories.csv", trajectory)
    write(root / "layers.csv", stats)
    write(root / "summary.csv", summary)
    for r in sorted(summary, key=lambda row: row["late"]):
        print(
            f"{r['arm']:20} {r['loss']:.5f} {r['late']:.5f} {r['delta_late']:+.5f} {r['wins']} {100 * r['accuracy']:.3f}% {r['final_rms']:.3f}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[711, 712])
    p.add_argument("--arms", nargs="+", default=job.SCREEN)
    a = p.parse_args()
    report(a.root, a.arms, a.seeds)
