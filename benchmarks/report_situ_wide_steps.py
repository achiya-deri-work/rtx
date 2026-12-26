"""Reconstruct update RMS by projection and depth from verified trajectory probes."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from benchmarks.archive_sources import same_sources

from . import probe_situ_wide_rms as probe
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

ROOT = probe.study.ROOT
task = probe.task


def check(d, ref, rule, k):
    assert d["script"] == task.control.signature(Path(probe.__file__))
    assert same_sources(
        d["sources"],
        probe.study.signatures(),
        "0083010e051dad0d0db7707f324b325f9071925538b60fd05b7d342f68b9c593",
    )
    assert (
        d["seed"] == ref["seed"] == probe.SEED and d["rule"] == rule and d["arm"] == k
    )
    assert d["init"] == ref["init"] and d["torch"] == ref["torch"]
    assert d["history"] == ref["history"][k][: probe.STEPS[-1]]
    todo = {
        (s, i, name)
        for s in probe.STEPS
        for i in range(4)
        for name in ("gate", "up", "down")
    }
    for step, layer, name, values in d["probes"]:
        assert (step, layer, name) in todo
        todo.remove((step, layer, name))
        assert len(values) == 128
        for weight, delta in values:
            assert 0 < weight < math.inf and 0 < delta < math.inf
            if rule == "rms":
                assert abs(delta - 6e-5) < 1e-9
    assert not todo


def report(root):
    out = []
    first = {}
    for rule, src in (("shape", task.ROOT), ("rms", root)):
        ref = task.control.study.load(src / f"muon{probe.SEED}.json")
        for k in ("packed", "baseline"):
            file = root / f"probe_{rule}_{k}.json"
            if file.exists():
                d = task.control.study.load(file)
            else:
                with gzip.open(str(file) + ".gz") as f:
                    d = json.load(f)
            check(d, ref, rule, k)
            for step in probe.STEPS:
                for name in ("gate", "up", "down", "all"):
                    for layer in (0, 1, 2, 3, "all"):
                        entries = [
                            v
                            for s, i, n, values in d["probes"]
                            if s == step and layer in (i, "all") and name in (n, "all")
                            for v in values
                        ]
                        if step == 1 and name == "all" and layer == "all":
                            init = [x for x, _ in entries]
                            assert first.setdefault(k, init) == init
                        norms = [x for x, _ in entries]
                        delta = [y / 3e-4 for _, y in entries]
                        rel = [100 * y / x for x, y in entries]
                        out.append(
                            {
                                "rule": rule,
                                "arm": k,
                                "step": step,
                                "matrix": name,
                                "layer": layer,
                                "count": len(entries),
                                "weight_rms": mean(norms),
                                "mean_update_before_lr": mean(delta),
                                "aggregate_update_before_lr": math.sqrt(
                                    mean(v * v for v in delta)
                                ),
                                "relative_pct": mean(rel),
                                "p05": quantile(delta, 0.05),
                                "p95": quantile(delta, 0.95),
                            }
                        )
    write(root / "steps.csv", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    args = p.parse_args()
    for row in report(args.root):
        if row["matrix"] == row["layer"] == "all":
            print(
                row["rule"],
                row["arm"],
                row["step"],
                *[
                    round(row[k], 6)
                    for k in (
                        "mean_update_before_lr",
                        "aggregate_update_before_lr",
                        "relative_pct",
                    )
                ],
            )
