"""Recompute phase and full-step results from E128 priority measurements."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .score_nvfp4_goal import quantile


def stats(run, base, filename, model):
    candidate = run["candidate"]
    data = run if model else run[base + "_pair"]
    groups = data["groups"]
    assert len(groups) == 4
    for group in groups:
        assert set(group) == {base, "publish"}
        assert all(len(v) == 4 for v in group.values())
    phases = (
        ["update"]
        if model
        else ["forward", "backward", "optimizer", "update", "forward_backward"]
    )
    for j, phase in enumerate(phases):

        def us(row, j=j):
            value = row if model else row[j] if j < 4 else sum(row[:2])
            assert value > 0
            return 1000 * value

        ratios = [
            median(map(us, g[base])) / median(map(us, g["publish"])) for g in groups
        ]
        paired = 1 / median(1 / r for r in ratios)
        if model or j < 4:
            logged = data["gain"] if model else data["speedup"][j]
            assert abs(paired - logged) < 1e-6
        summary = {
            "file": filename,
            "optimizer": run["opt" if model else "optimizer"],
            "candidate": candidate,
            "sweep_mib": run.get("intervening_bytes", 0) // 2**20,
            "control": base,
            "phase": phase,
            "ratio": paired,
            "wins": sum(x > 1 for x in ratios),
            "groups_ge_135": sum(x >= 1.35 for x in ratios),
        }
        for i, r in enumerate(ratios, 1):
            summary[f"group{i}"] = r
        for key, label in ((base, "control"), ("publish", "candidate")):
            values = [us(r) for g in groups for r in g[key]]
            for percentile in (50, 95, 99):
                summary[f"{label}_p{percentile}_us"] = quantile(
                    values, percentile / 100
                )
        yield summary


def report(root):
    rows = []
    for path in sorted(root.glob("*.json")):
        data = json.loads(path.read_text())
        model = "history" in data
        if model:
            assert (data["tokens"], data["steps"], data["depth"], data["experts"]) == (
                32768,
                524,
                4,
                128,
            )
            assert data["history"]["separate"] == data["history"]["publish"]
            assert len(data["history"]["publish"]) == 524
            assert [x["step"] for x in data["checks"]] == [12, 140, 268, 396, 524]
            assert all(
                c["validation"]["separate"] == c["validation"]["publish"]
                for c in data["checks"]
            )
            assert data["counts"]["publish"]["packed"] == [
                "KeepForward",
                "KeepTranspose",
            ]
            assert data["counts"]["separate"]["packed"] == ["StreamingSquareWeights"]
            rows.extend(stats(data, "separate", path.name, True))
        else:
            assert data["shape"] == [128, 256, 4, 768, 128]
            # The independent FP32 screens precede the paired RNG reset.
            # Forward is deterministic. Backward uses stochastic rounding.
            checks = data["checks"]
            assert checks["nv"][0] == checks[data["candidate"]][0]
            for values in checks.values():
                assert len(values) == 5
                assert all(c > 0.85 and error < 0.6 for c, error in values)
            for base in ("mx", "nv"):
                rows.extend(stats(data, base, path.name, False))
    with (root / "timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
