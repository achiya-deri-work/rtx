"""Recompute and check the E128 output fusion study against its archived controls."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median

from . import live_situ_shared_output as exp
from .report_situ_shared_dx import phases

report = exp.report


def check(data, live, control):
    assert data["control"] == control
    assert (data["steps"], data["repeats"], data["gap_s"]) == (524, 32, 4)
    assert (data["depth"], data["tokens"], data["experts"], data["params"]) == (
        4,
        32768,
        128,
        165584904,
    )
    assert all(
        data[k] == live[k]
        for k in ("seed", "opt", "device", "orders", "vector", "lanes", "torch")
    )
    assert data["reverse"] == (data["opt"] == "muon")
    # The live comparison uses one rewrite object for both precision paths.
    # The step harness instantiates one per graph.
    counts = live["counts"].copy()
    mx_site = "rtx_experimental.mx_glu_adjoint.default"
    assert counts.pop(mx_site) == data["depth"]
    assert data["counts"]["publish"] == counts
    if control == "mx":
        assert data["counts"][control] == {mx_site: data["depth"]}
    else:
        counts.pop("shared_output")
        assert data["counts"][control] == counts
    assert data["counts"]["publish"]["shared_output"] == 4
    assert data["counts"][control].get("shared_dx", 0) == (
        4 if control == "separate" else 0
    )
    assert data["counts"][control].get("shared_output", 0) == 0
    assert [c["step"] for c in data["checks"]] == [12, 140, 268, 396, 524]
    for key in (control, "publish"):
        rows = data["phase_ms"][key]
        assert len(rows) == 16 and all(
            len(r) == 3 and all(isfinite(x) and x > 0 for x in r) for r in rows
        )
        assert (
            data["history"][key] == live["history"]["mx" if key == "mx" else "nv"][:524]
        )
    for c in data["checks"]:
        assert all(report.valid(v) for v in c["validation"].values())
        if control == "separate":
            assert c["validation"]["publish"] == c["validation"]["separate"]
    assert len(data["groups"]) == 4
    for g, r in zip(data["groups"], data["ratios"], strict=True):
        for k in (control, "publish"):
            assert len(g[k]) == 4 and all(isfinite(t) and t > 0 for t in g[k])
        assert r == median(g[control]) / median(g["publish"])
    assert data["gain"] == 1 / median(1 / r for r in data["ratios"])


def summarize(root):
    steps, times, overhead = [], [], []
    for i, opt in enumerate(("adamw", "muon")):
        live = report.load(root / f"live{i}.json")
        report.audit(live, opt)
        assert live["fusion"] == exp.signatures()
        assert live["counts"]["shared_output"] == live["counts"]["shared_dx"] == 4
        prior = report.load(exp.ROOT.parent / f"live{i}.json")
        assert prior["history"] == live["history"]
        for a, b in zip(prior["rows"], live["rows"], strict=True):
            assert (a["key"], a["step"]) == (b["key"], b["step"])
            assert a["tracked"]["score"] == b["tracked"]["score"]
        for clock in ("gpu_ms", "train_ms", "wall_ms"):
            times.append(report.by_clock(live, clock))
        for k in ("nv", "mx"):
            overhead.append(report.quality(live, k))
        ref = report.load(exp.pair.control.REFERENCE)
        reference_scores = None
        for label, control in (("res", "separate"), ("mx", "mx")):
            data = report.load(root / f"{label}{i}.json")
            assert all(data[k] == ref[k] for k in ("init", "data", "validation"))
            check(data, live, control)
            scores = [c["validation"]["publish"] for c in data["checks"]]
            if reference_scores is None:
                reference_scores = scores
            else:
                assert scores == reference_scores
            for k in (control, "publish"):
                steps.append({"control": control, **phases(data, k)})
    report.write(root / "steps.csv", steps)
    report.write(root / "timing.csv", times)
    report.write(root / "overhead.csv", overhead)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=exp.ROOT)
    summarize(parser.parse_args().folder)
