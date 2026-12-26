"""Decompose native masked-byte losses using the same MXFP8 readout."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("docs/nvfp4_goal")
SOURCES = {
    "dense512": "masked_dense/d512/curves.csv",
    "dense1024": "masked_dense/d1024/curves.csv",
    "E32": "masked_e32/per_sample/scores.csv",
    "E128": "masked_e128/curves.csv",
}
STEPS = (384, 756, 1128, 1500)
SEEDS = (741, 742, 743)
OPTS = ("adamw", "muon")


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    native, common = {}, {}
    for r in rows:
        key = r["optimizer"], int(r["step"]), int(r["seed"])
        if key[1] not in STEPS:
            continue
        target = common if r.get("mode") == "common_mx" else native
        assert key not in target
        target[key] = (float(r["mx_loss"]), float(r["nv_loss"]))
        if "common_loss" in r:
            assert key not in common
            common[key] = (float(r["mx_loss"]), float(r["common_loss"]))
    assert native.keys() == common.keys() == set(product(OPTS, STEPS, SEEDS))
    for key, (mx, nv) in native.items():
        ref, shared = common[key]
        assert mx == ref and all(0 < v < float("inf") for v in (mx, nv, shared))
        yield key, (nv - mx, shared - mx, nv - shared)


def report(out, root=ROOT):
    results = []
    for name, source in SOURCES.items():
        data = dict(read(root / source))
        for opt, step in product(OPTS, STEPS):
            group = [data[opt, step, s] for s in SEEDS]
            result = {"model": name, "optimizer": opt, "step": step}
            for label, values in zip(
                ("native", "common_mx", "readout"), zip(*group), strict=True
            ):
                result[label] = mean(values)
                result[label + "_sd"] = stdev(values)
                result[label + "_positive"] = sum(v > 0 for v in values)
            results.append(result)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    report(ROOT / "masked_penalty.csv")
