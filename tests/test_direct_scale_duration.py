"""Paired four-seed limits, with accuracy expressed in percentage points."""

import pytest

from benchmarks.report_direct_scale_duration import summarize


def test_bounds():
    rows = [
        {
            "policy": "both",
            "seed": 711 + i,
            "delta_loss": 0.001 * i,
            "delta_accuracy_pp": -0.1 * i,
        }
        for i in range(4)
    ]
    gate = {"loss": 0.004, "accuracy": 0.004}
    r = summarize(rows, gate)
    assert r["passes"]
    assert r["delta_loss_limit"] == pytest.approx(0.003019, abs=1e-6)
    assert r["delta_accuracy_pp_limit"] == pytest.approx(-0.3019, abs=1e-4)
    for key in gate:
        assert not summarize(rows, {**gate, key: 0.003})["passes"]
    for invalid in (
        rows[1:],
        rows[1:] + [rows[1]],
        rows[:-1] + [{**rows[-1], "policy": "base"}],
    ):
        with pytest.raises(ValueError):
            summarize(invalid, gate)
