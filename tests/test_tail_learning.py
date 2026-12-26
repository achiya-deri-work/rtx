"""Matched-data/time, readout and control checks for long D1024 comparisons."""

from copy import deepcopy

import pytest

from benchmarks import report_tail_learning as report


def record():
    controls = {}
    arms = {}
    for mode in ("mx", "nv"):
        factor = 1 if mode == "mx" else 1.25
        marks = [("matched", s, s) for s in report.MILESTONES]
        if mode == "nv":
            marks.extend(("time", s, 5 + round((s - 5) * factor)) for s in report.LATE)
        intervals = []
        points = []
        prev = 5
        for kind, reference, step in marks:
            while step > prev:
                size = min(50, step - prev)
                prev += size
                intervals.append([prev, size * 10 / factor])
            held = {
                label: [[1.0 + int(mode == "nv" and label == "native") * 0.01, 0.7]]
                * 16
                for label in report.VIEWS
            }
            points.append(
                {
                    "step": step,
                    "reference_step": reference,
                    "kind": kind,
                    "ms": (step - 5) * 10 / factor,
                    "held": held,
                }
            )
        scores = [[1.0, 0.5, 1.0]] * prev
        controls[mode] = {
            "init": "A",
            "end": mode,
            "rng": "s",
            "plans": {},
            "scores": scores[:53],
        }
        arms[mode] = {
            "setup": deepcopy(controls[mode]),
            "intervals": intervals,
            "step": prev,
            "scores": scores,
            "records": points,
        }
    cfg = {"seed": 713, "batch": 64, "optimizer": "muon"}
    common = {"board": "gpu0", "torch": "test"}
    return {**common, **cfg, "models": arms}, {
        **common,
        "setup": cfg,
        "models": controls,
    }


def test_windows():
    r, prior = record()
    result = report.results("sample", r, prior)
    late = [v for v in result if v["budget"] == "time"]
    assert len(late) == 5
    for row in late:
        assert row["nv_targets"] > row["mx_targets"]
        assert row["native_loss_gap"] == pytest.approx(0.01)
        assert row["mx_loss_gap"] == 0
        assert row["bf16_loss_gap"] == 0


@pytest.mark.parametrize(
    "change",
    ["rng", "budget", "heldout", "missing", "interval", "ref", "init", "order"],
)
def test_corrupted_control(change):
    r, prior = record()
    arm = r["models"]["nv"]
    if change == "rng":
        arm["setup"]["rng"] = "invalid"
    elif change == "budget":
        arm["intervals"][-1][1] += 100
        arm["records"][-1]["ms"] += 100
    elif change == "heldout":
        arm["records"][-1]["held"]["mx"].pop()
    elif change == "missing":
        arm["records"].pop()
    elif change == "interval":
        arm["intervals"][3][1] = float("nan")
    elif change == "init":
        arm["setup"]["init"] = prior["models"]["nv"]["init"] = "B"
    elif change == "order":
        arm["records"][-2]["step"] = arm["records"][-3]["step"]
        arm["records"][-2]["ms"] = arm["records"][-3]["ms"]
    else:
        r["models"]["mx"]["records"][1]["held"]["mx"][0] = [0.1, 0.1]
    with pytest.raises(ValueError):
        report.results("sample", r, prior)


def test_budget():
    class Clock:
        n = 1200
        elapsed = 1195 * 8

        def until(self, n):
            self.elapsed += (n - self.n) * 8
            self.n = n

    clock = Clock()
    report.train.Training.budget(clock, 11950)
    assert 0 <= 11950 - clock.elapsed < 8
    with pytest.raises(ValueError):
        report.train.Training.budget(clock, 9000)
