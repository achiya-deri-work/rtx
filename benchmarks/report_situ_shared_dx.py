"""Verify shared dX fusion against both NVFP4 and the paired MXFP8 control."""

import argparse
from math import inf
from pathlib import Path
from statistics import median

from . import live_situ_shared_dx as exp

pair = exp.pair
report = exp.report


def check_steps(run, live):
    assert (run["experts"], run["depth"], run["tokens"], run["params"]) == (
        128,
        4,
        32768,
        165584904,
    )
    assert run["control"] == "separate" and run["inline_phases"]
    assert (run["steps"], run["repeats"], run["gap_s"]) == (524, 32, 4)
    assert run["reverse"] == (live["opt"] == "muon")
    assert all(
        run[k] == live[k]
        for k in ("opt", "orders", "seed", "device", "torch", "vector", "lanes")
    )
    ref = report.load(pair.control.REFERENCE)
    assert all(run[k] == ref[k] for k in ("init", "validation", "data"))
    for key in ("separate", "publish"):
        counts = run["counts"][key]
        assert counts.get("shared_dx", 0) == (4 if key == "publish" else 0)
        assert all(counts[k] == 4 for k in pair.live.study.inline.ROLES)
        assert counts["bytes"] == pair.live.study.inline.REMOVED
        assert run["history"][key] == live["history"]["nv"][:524]
        assert len(run["phase_ms"][key]) == 16
        assert all(
            len(row) == 3 and all(0 < x < inf for x in row)
            for row in run["phase_ms"][key]
        )
    assert [c["step"] for c in run["checks"]] == [12, 140, 268, 396, 524]
    for c in run["checks"]:
        v = c["validation"]
        assert v["separate"] == v["publish"] and report.valid(v["publish"])
    assert len(run["groups"]) == 4
    for g, ratio in zip(run["groups"], run["ratios"], strict=True):
        for key in ("separate", "publish"):
            assert len(g[key]) == 4 and all(0 < x < inf for x in g[key])
        assert ratio == median(g["separate"]) / median(g["publish"])
    assert run["gain"] == 1 / median(1 / r for r in run["ratios"])


def phases(run, key):
    f, b, o = (median(p) for p in zip(*run["phase_ms"][key], strict=True))
    return dict(
        opt=run["opt"],
        implementation=key,
        forward_ms=f,
        backward_ms=b,
        optimizer_ms=o,
        update_ms=median(t for g in run["groups"] for t in g[key]),
        resident_mib=run["resident_bytes"][key] / 2**20,
        paired_gain=run["gain"] if key == "publish" else 1.0,
        **{
            f"group{i + 1}": r if key == "publish" else 1.0
            for i, r in enumerate(run["ratios"])
        },
    )


def summarize(folder):
    times, costs, steps = [], [], []
    for i, opt in enumerate(("adamw", "muon")):
        original = report.load(pair.ROOT / f"{opt}.json")
        live = report.load(folder / f"live{i}.json")
        run = report.load(folder / f"joined{i}.json")
        report.audit(original, opt)
        report.audit(live, opt)
        assert live["fusion"] == exp.signatures()
        assert live["counts"]["shared_dx"] == 4
        assert live["history"] == original["history"]
        for a, b in zip(live["rows"], original["rows"], strict=True):
            for field in ("tracked", "off"):
                assert a[field]["score"] == b[field]["score"]
        check_steps(run, live)
        steps.extend(phases(run, k) for k in ("separate", "publish"))
        for label, doc in (("original", original), ("fused", live)):
            times.extend(
                {"schedule": label, **report.by_clock(doc, k)}
                for k in ("gpu_ms", "train_ms", "wall_ms")
            )
            costs.extend(
                {"schedule": label, **report.quality(doc, k)} for k in report.KEYS
            )
    report.write(folder / "steps.csv", steps)
    report.write(folder / "timing.csv", times)
    report.write(folder / "overhead.csv", costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=exp.ROOT)
    summarize(parser.parse_args().folder)
