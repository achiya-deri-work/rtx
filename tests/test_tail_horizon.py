"""Invariants for the fixed-data and independently sampled equal-time readouts."""

import numpy as np
import pytest

from benchmarks import tail_horizon as h


def test_split(monkeypatch):
    monkeypatch.setattr(h, "MAX", 4)
    width = 8 * 513
    data = np.arange((8 + 144) * width, dtype=np.int32)
    train, extra, held = h.split(data)
    assert train.shape == (4, 16, 513)
    assert extra.shape == (128, 8, 513)
    assert held.shape == (16, 8, 513)
    assert np.array_equal(
        np.concatenate([v.ravel() for v in [train, extra, held]]), data
    )
    with pytest.raises(ValueError, match="overlap"):
        h.split(data[:-1])


def test_schedule(monkeypatch, tmp_path):
    times = tmp_path / "timings.csv"
    times.write_text("pair,seed,speed\nvo,713,1.07\nvo,714,1.08\n")
    monkeypatch.setattr(h, "TIMINGS", times)
    for seed in (713, 714, 715, 716):
        assert h.schedule("mx", seed) == {n: n for n in h.POINTS}
        steps = h.schedule("vo", seed)
        assert steps[4500] == (4815 if seed % 2 else 4860)
        assert list(steps.values()) == sorted(set(steps.values()))
    times.write_text("pair,seed,speed\nvo,713,1.25\n")
    with pytest.raises(ValueError, match="budget"):
        h.schedule("vo", 713)


def test_prefix():
    ref = {
        k: 0
        for k in [
            "name",
            "seed",
            "init",
            "matrices",
            "tokens",
            "heldout",
            "board",
            "torch",
            "lr",
            "start",
            "sigma",
            "policy",
            "depth",
            "source",
            "warm",
            "steps",
            "final",
            "rng",
        ]
    }
    ref["records"] = [{"step": 1500, "seconds": 2, "native": {"loss": 0.7}}]
    measured = {**ref, "records": [{**ref["records"][0], "seconds": 3}]}
    h.check_prefix(measured, ref)
    with pytest.raises(ValueError, match="control"):
        h.check_prefix({**measured, "rng": "different"}, ref)
    with pytest.raises(ValueError, match="history"):
        h.check_prefix({**measured, "records": [{"step": 1500}]}, ref)


def test_equal_time_readout_and_rng(monkeypatch):
    from benchmarks import report_tail_horizon as report

    steps = {n: n + 17 for n in h.POINTS}
    monkeypatch.setattr(h, "schedule", lambda arm, seed: steps)
    data = [{"step": n, "rng": str(n)} for n in h.POINTS]
    other = [{"step": n, "rng": str(n)} for n in steps.values()]
    r = {"seed": 713, "arm": "vo", "prefix_rng": "s", "scores": data + other}
    assert [v["step"] for v in report.series(r, "data").values()] == list(h.POINTS)
    assert [v["step"] for v in report.series(r, "time").values()] == list(
        steps.values()
    )
    report.aligned(r, {**r, "scores": data})
    with pytest.raises(ValueError, match="Rounding"):
        report.aligned(r, {**r, "scores": data[:-1]})


def test_duration_weights():
    from benchmarks import report_tail_horizon as report

    def row(begin, end, loss):
        return {
            "begin": begin,
            "end": end,
            "seconds": (end - begin) * 0.04,
            "loss": loss,
            "norm": 1,
            "clip": 0,
        }

    stats = report.performance(
        {
            "peak": 2**20,
            "intervals": [row(1500, 2500, 1), row(2500, 4500, 0.7), row(4500, 4800, 0)],
        }
    )
    assert stats["ms"] == 40
    assert stats["train_loss"] == pytest.approx(0.8)
    assert stats["peak_mib"] == 1


def test_window_interpolates_means():
    from benchmarks import report_tail_horizon as report

    records = {n: {k: float(n) for k in report.METRICS} for n in range(1550, 4501, 50)}
    assert report.interpolate(records, 2025)["native_loss"] == 1925
    assert report.interpolate(records, 4500)["common_loss"] == 4400
    with pytest.raises(KeyError):
        report.interpolate(records, 4501)
