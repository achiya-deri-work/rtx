"""Audit the input and weight gradient intervention, holding NVFP4 outputs fixed."""

import argparse
import json
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from . import report_masked_precision_directions as phase

DEFAULT = phase.DEFAULT / "gradients"
SOURCES = {"nn": "nn", "mm": "nm"}


def controls(r):
    rows = [
        {"step": t["step"], "native": t["native"]["B"], "common": t["common"]}
        for t in r["records"]
    ]
    return {
        "records": rows,
        "history": r["history"]["B"],
        "additional": {
            "native": r["final"]["B"]["B"]["extra"],
            "common": r["final"]["B"]["A"]["extra"],
        },
    }


def load_pair(root, opt, seed):
    runs = phase.load_pair(phase.DEFAULT, opt, seed)
    ref = runs["nn"][1]
    digest = sha256(
        Path(__file__).with_name("masked_precision_gradients.py").read_bytes()
    ).hexdigest()
    results = {}
    for key in phase.CELLS:
        r = json.loads((root / f"{opt}{seed}_{key}.json").read_bytes())
        assert r["source"] == digest and r["grad"] == key
        for field in (
            "archive",
            "init",
            "data",
            "validation",
            "extra",
            "seed",
            "opt",
            "device",
            "torch",
        ):
            assert r[field] == ref[field]
        assert r["history"][0][:2] == ref["history"]["B"][0][:2]
        if key in SOURCES:
            target = controls(runs[SOURCES[key]][1])
            assert (
                r["history"] == target["history"][:105]
                and r["records"] == target["records"][:2]
            )
            assert r["additional"] is None
            results[key] = target
        else:
            assert len(r["history"]) == 1500 and [
                row["step"] for row in r["records"]
            ] == list(phase.STEPS)
            assert all(
                0 < loss < 100 and 0 <= acc <= 1 and isfinite(norm) and norm > 0
                for loss, acc, norm in r["history"]
            )
            assert r["rng"] == ref["rng"]["B"]
            results[key] = r
    assert len({r["history"][0][2] for r in results.values()}) == 4
    return results


def effects(s):
    # Labels are dX and dW, m = MXFP8 and n = NVFP4.
    # Report changes from replacing one or both NVFP4 paths with MXFP8.
    return {
        **s,
        "dx": s["mn"] - s["nn"],
        "dw": s["nm"] - s["nn"],
        "both": s["mm"] - s["nn"],
        "interaction": s["mm"] - s["mn"] - s["nm"] + s["nn"],
    }


def report(root):
    rows = []
    grouped = {}
    for opt, seed in product(phase.OPTS, phase.SEEDS):
        runs = load_pair(root, opt, seed)
        for i, step in enumerate((*phase.STEPS, 1500)):
            split = "extra" if i == len(phase.STEPS) else "held"
            for readout in ("common", "native"):
                scores = {
                    k: (r["additional"] if split == "extra" else r["records"][i])[
                        readout
                    ]
                    for k, r in runs.items()
                }
                assert all(
                    0 < loss < 100 and 0 <= acc <= 1 for loss, acc in scores.values()
                )
                for j, metric in enumerate(("loss", "accuracy_pp")):
                    values = effects(
                        {k: scores[k][j] * (100 if j else 1) for k in phase.CELLS}
                    )
                    fields = {
                        "opt": opt,
                        "split": split,
                        "readout": readout,
                        "step": step,
                        "metric": metric,
                    }
                    rows.append({**fields, "seed": seed, **values})
                    grouped.setdefault(tuple(fields.items()), []).append(values)
    means = []
    for fields, points in grouped.items():
        row = dict(fields)
        assert len(points) == 3
        for k in points[0]:
            v = [p[k] for p in points]
            row[k] = mean(v)
            if k not in phase.CELLS:
                row[k + "_sd"] = stdev(v)
                row[k + "_wins"] = sum(
                    x < 0 if row["metric"] == "loss" else x > 0 for x in v
                )
        means.append(row)
        if row["metric"] == "loss" and row["step"] == 1500:
            print(
                row["opt"],
                row["split"],
                row["readout"],
                *(
                    round(row[k], 6)
                    for k in ("nn", "mn", "nm", "mm", "dx", "dw", "both", "interaction")
                ),
            )
    phase.write(root / "paired.csv", rows)
    phase.write(root / "means.csv", means)
    phase.write(root / "late.csv", late(rows))


def late(rows):
    """Average the last four original-window checkpoints within each seed."""
    out = []
    for opt, readout, metric in product(
        phase.OPTS, ("native", "common"), ("loss", "accuracy_pp")
    ):
        seeds = []
        for seed in phase.SEEDS:
            selected = [
                r
                for r in rows
                if (r["opt"], r["seed"], r["split"], r["readout"], r["metric"])
                == (opt, seed, "held", readout, metric)
                and r["step"] in phase.STEPS[-4:]
            ]
            assert tuple(r["step"] for r in selected) == phase.STEPS[-4:]
            seeds.append(
                effects({k: mean(r[k] for r in selected) for k in phase.CELLS})
            )
        for k in ("dx", "dw", "both", "interaction"):
            values = [s[k] for s in seeds]
            out.append(
                {
                    "opt": opt,
                    "readout": readout,
                    "metric": metric,
                    "change": k,
                    **{f"seed{s}": v for s, v in zip(phase.SEEDS, values, strict=True)},
                    "mean": mean(values),
                    "sd": stdev(values),
                }
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    report(parser.parse_args().root)
