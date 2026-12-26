"""Reconcile gradient energy, clipping frequency and depth in the E36 probes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .eden_banks import file
from .eden_banks_cross import OPTIMIZERS, SOURCE, STEPS
from .report_eden_banks import audit
from .report_eden_matrix import write

PARTS = {
    "attention": ("q", "k", "v", "o"),
    "routed": ("expert_gate", "expert_up", "expert_down"),
    "shared": ("shared_gate", "shared_up", "shared_down"),
    "other": ("router", "tied", "norm"),
}
WINDOWS = ((1, 100), (101, 300), (301, 600), (501, 600), (1, 600))


def read(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        data = list(reader)
    if [int(r["step"]) for r in data] != list(range(1, STEPS + 1)):
        raise ValueError("Missing updates")
    series = {k: np.array([float(row[k]) for row in data]) for k in data[0]}
    series.pop("step")
    pre, post = series.pop("pre"), series.pop("post")
    if (
        not np.isfinite([pre, post, *series.values()]).all()
        or np.min(list(series.values())) < 0
        or min(pre) <= 0
    ):
        raise ValueError("Invalid measurements")
    np.testing.assert_allclose(pre, np.sqrt(sum(series.values())), rtol=2e-5, atol=1e-7)
    np.testing.assert_allclose(
        post, pre * np.minimum(1, 1 / (pre + 1e-6)), rtol=2e-5, atol=1e-7
    )
    return pre, post, series


def compute(pre, post, group, depth):
    if set(group) != {k for values in PARTS.values() for k in values} or set(depth) != {
        str(i) for i in range(-1, 6)
    }:
        raise ValueError("Unexpected parameter names")
    total = sum(group.values())
    np.testing.assert_allclose(total, sum(depth.values()), rtol=1e-9)
    by_part = {name: sum(group[k] for k in keys) for name, keys in PARTS.items()}
    by_part["matrices"] = by_part["attention"] + by_part["routed"] + by_part["shared"]
    by_part["all"] = total
    for first, last in WINDOWS:
        w = slice(first - 1, last)
        for kind, tensors in (("part", by_part), ("group", group), ("layer", depth)):
            for label, sq in tensors.items():
                energy = sq[w]
                share = energy / total[w]
                norm = np.sqrt(energy)
                yield {
                    "first": first,
                    "last": last,
                    "kind": kind,
                    "name": label,
                    "mean_norm": norm.mean(),
                    "median_norm": np.median(norm),
                    "p95_norm": np.quantile(norm, 0.95),
                    "p99_norm": np.quantile(norm, 0.99),
                    "mean_share_pct": 100 * share.mean(),
                    "median_share_pct": 100 * np.median(share),
                    "above_one_pct": 100 * np.mean(norm > 1),
                    "remaining_above_one_pct": 100 * np.mean(total[w] - energy > 1),
                    "global_clip_pct": 100 * np.mean(pre[w] > 1),
                    "global_median_multiplier": np.median(post[w] / pre[w]),
                }


def report(base, root):
    controls = audit(base, STEPS, SOURCE)
    probe = hashlib.sha256(
        Path(__file__).with_name("profile_eden_bank_norms.py").read_bytes()
    ).hexdigest()
    out = []
    for opt in OPTIMIZERS:
        for policy in ("mx", "constant"):
            folder = root / opt / policy
            row = json.loads(file(root, opt, policy, 711).read_text())
            ref = controls[opt, policy, 711]
            if (
                row["probe"] != probe
                or not row["untimed"]
                or row["source"] != SOURCE
                or any(
                    row[k] != v
                    for k, v in ref.items()
                    if k not in ("records", "bank_source")
                )
                or row["records"][0] != ref["records"][0]
            ):
                raise ValueError("Mismatched cohort")
            pre, post, group = read(folder / "group.csv")
            check, after, depth = read(folder / "depth.csv")
            np.testing.assert_array_equal(check, pre)
            np.testing.assert_array_equal(post, after)
            for i, r in enumerate(row["records"][1:]):
                interval = pre[i * 100 : (i + 1) * 100]
                if (
                    int((interval > 1).sum()) != r["clipped"]
                    or abs(interval.mean() - r["grad_norm_mean"]) > 1e-5
                ):
                    raise ValueError("Clipping mismatch")
            for datum in compute(pre, post, group, depth):
                out.append({"optimizer": opt, "policy": policy, **datum})
    write(root, "summary", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    report(args.base, args.root)
