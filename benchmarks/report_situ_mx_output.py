"""Audit E128 logging cadence, MXFP8 controls and matched wall times."""

import argparse
import math
from pathlib import Path
from statistics import median

from . import live_situ_mx_output as exp
from . import probe_situ_logging as probe
from .report_situ_shared_dx import phases

report = exp.report


def cadence(record, prior):
    assert record["source"] == exp.pair.signature(Path(probe.__file__))
    assert all(
        record[k] == prior[k] for k in ("seed", "opt", "device", "torch", "counts")
    )
    cursor = {"mx": 100, "nv": 100}
    rows = record["rows"]
    assert len(rows) == 64
    stream = iter(rows)
    for group, order in enumerate(prior["orders"]):
        for label in order:
            key = "mx" if label == "A" else "nv"
            first = bool((cursor[key] - 100) // 50 % 2)
            for sync in (first, not first):
                row = next(stream)
                cursor[key] += 25
                assert (row["group"], row["key"], row["sync"], row["step"]) == (
                    group,
                    key,
                    sync,
                    cursor[key],
                )
                assert 0 < row["ms"] < math.inf
    for key, step in cursor.items():
        assert step == 900 and record["history"][key] == prior["history"][key][:step]
    for sync in (False, True):
        ratios = probe.ratios(rows, sync)
        out = {
            "opt": record["opt"],
            "interval": 1 if sync else 25,
            "paired": median(ratios),
        }
        for key in cursor:
            values = [r["ms"] for r in rows if r["key"] == key and r["sync"] == sync]
            assert len(values) == 16
            out[key + "_ms"] = median(values)
        yield {**out, **{f"group{i + 1}": v for i, v in enumerate(ratios)}}


def validate_pair(data, prior):
    assert (
        data["control"] == "separate" and data["repeats"] == 32 and data["gap_s"] == 4
    )
    assert all(
        data[k] == prior[k]
        for k in ("seed", "opt", "device", "torch", "orders", "vector", "lanes")
    )
    reference = report.load(exp.pair.control.REFERENCE)
    assert all(
        data[k] == reference[k]
        for k in ("init", "steps", "params", "data", "validation")
    )
    assert data["counts"]["publish"] == {
        **data["counts"]["separate"],
        "mx_dx": 4,
        "mx_output": 4,
    }
    assert data["counts"]["separate"] == {"rtx_experimental.mx_glu_adjoint.default": 4}
    assert [r["step"] for r in data["checks"]] == [12, 140, 268, 396, 524]
    for row in data["checks"]:
        assert row["validation"]["publish"] == row["validation"]["separate"]
        assert report.valid(row["validation"]["publish"])
    for key in ("separate", "publish"):
        assert data["history"][key] == prior["history"]["mx"][:524]
        times = data["phase_ms"][key]
        assert len(times) == 16 and all(
            len(t) == 3 and all(0 < v < math.inf for v in t) for t in times
        )
    assert len(data["groups"]) == 4
    for group, ratio in zip(data["groups"], data["ratios"], strict=True):
        assert all(
            len(v) == 4 and all(0 < t < math.inf for t in v) for v in group.values()
        )
        assert ratio == median(group["separate"]) / median(group["publish"])
    assert data["gain"] == 1 / median(1 / r for r in data["ratios"])


def summarize(root):
    steps, costs, clocks, host = [], [], [], []
    estimates = []
    for i, opt in enumerate(("adamw", "muon")):
        prior = report.load(exp.ROOT.parent / f"live{i}.json")
        report.audit(prior, opt)
        costs.extend(cadence(report.load(root / f"logtest{i}.json"), prior))
        data = report.load(root / f"matched{i}.json")
        validate_pair(data, prior)
        for key in ("separate", "publish"):
            steps.append(phases(data, key))
        live = report.load(root / f"both{i}.json")
        report.audit(live, opt)
        assert live["fusion"] == exp.signatures()
        assert live["counts"]["mx_output"] >= 4 and live["counts"]["mx_dx"] == 4
        assert live["counts"]["shared_dx"] == live["counts"]["shared_output"] == 4
        assert all(
            live[k] == prior[k] for k in ("history", "orders", "vector", "lanes")
        )
        for clock in ("gpu_ms", "train_ms", "wall_ms"):
            clocks.append(report.by_clock(live, clock))
        estimates.extend(report.estimate(live, n) for n in (100, 200, 300, 500))
        for key in ("mx", "nv"):
            host.append(report.quality(live, key))
    report.write(root / "cadence.csv", costs)
    report.write(root / "mx.csv", steps)
    report.write(root / "timing.csv", clocks)
    report.write(root / "overhead.csv", host)
    report.write(root / "estimates.csv", estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=exp.ROOT)
    summarize(parser.parse_args().root)
