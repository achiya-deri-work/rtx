"""Measure how sensitive the matched-time comparison is to its last checkpoint."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean

from .eden_matrix import MODELS, OPTIMIZERS, SEEDS, STEPS, recipe_id
from .report_eden_matrix import curve, interpolate, write
from .run_eden_matrix import checked, match, record_path


def integral(points):
    """Exact average of the linear interpolant on the observed interval."""
    return sum(
        (b[0] - a[0]) * (a[1] + b[1]) * 0.5 for a, b in itertools.pairwise(points)
    ) / (points[-1][0] - points[0][0])


def gaps(mx, nv):
    t = min(mx[-1][0], nv[-1][0])
    knots = sorted({x[0] for path in (mx, nv) for x in path if x[0] <= t})
    equal_time = []
    for s in knots:
        a = interpolate(mx, s)
        b = interpolate(nv, s)
        equal_time.append((s, b[1] - a[1]))
    equal_step = []
    for a, b in zip(mx, nv, strict=True):
        if a[1] != b[1]:
            raise ValueError("Unpaired readouts")
        equal_step.append((a[1], b[2] - a[2]))
    return {
        "mean_gap_time": integral(equal_time),
        "mean_gap_step": integral(equal_step),
        "last_gap_time": equal_time[-1][1],
        "last_gap_step": equal_step[-1][1],
        "mx_last_change": mx[-1][2] - mx[-2][2],
        "nv_last_change": nv[-1][2] - nv[-2][2],
    }


def report(root):
    identity = recipe_id()
    summary = []
    for name in MODELS:
        for opt in OPTIMIZERS:
            rows = []
            all_records = []
            for seed in SEEDS:
                paths = [record_path(root, name, opt, k, seed) for k in ("mx", "fixed")]
                if any(not p.is_file() for p in paths):
                    continue
                pair = [json.loads(p.read_text()) for p in paths]
                if any(r["records"][-1]["step"] != STEPS for r in pair):
                    continue
                for r, arm in zip(pair, ("mx", "fixed"), strict=True):
                    checked(r, name, opt, arm, seed, identity)
                all_records.extend(pair)
                rows.append(gaps(*map(curve, pair)))
            if len(rows) == len(SEEDS):
                match(all_records)
                summary.append(
                    {
                        "model": name,
                        "optimizer": opt,
                        **{k: mean(r[k] for r in rows) for k in rows[0]},
                    }
                )
    write(root, "time_sensitivity", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for row in report(args.root):
        print(
            row["model"],
            row["optimizer"],
            *[round(v, 5) for v in list(row.values())[2:]],
        )
