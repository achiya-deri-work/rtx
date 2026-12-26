"""Per-seed late readouts must be paired before comparing training formats."""

import pytest

from benchmarks.report_situ_panels import late_pairs


def points():
    return [
        {
            "opt": "muon",
            "seed": 712,
            "basis": basis,
            "mx_step": k,
            "nv_step": k + extra,
            "mx_ms": k,
            "nv_ms": k * (1.001 if extra else 0.8),
            "native_loss_mx": 0.6,
            "native_loss_nv": 0.605 if not extra else 0.59,
            "bf16_loss_mx": 0.599,
            "bf16_loss_nv": 0.601 if not extra else 0.586,
            "native_accuracy_mx": 80,
            "native_accuracy_nv": 81 if k != 2800 else 79,
            "bf16_accuracy_mx": 80,
            "bf16_accuracy_nv": 81,
        }
        for basis, extra in (("data", 0), ("time", 700))
        for k in range(2500, 3100, 100)
    ]


def test_late_gap_and_per_point_joint_wins():
    data, time = late_pairs(points())
    assert data["native_loss"] == pytest.approx(0.005)
    assert data["readout_loss"] == pytest.approx(0.003)
    assert data["native_joint_wins"] == 0
    assert data["max_budget_error_pct"] == ""
    assert time["native_joint_wins"] == 4
    assert time["bf16_joint_wins"] == 5
    assert time["native_accuracy"] == pytest.approx(0.6)
    assert time["max_budget_error_pct"] == pytest.approx(0.1)
    assert time["nv_last_step"] == 3700


@pytest.mark.parametrize(
    "key,value", [("basis", "data"), ("seed", 711), ("mx_step", 2900)]
)
def test_reject_mispaired_window(key, value):
    rows = points()
    rows[-1][key] = value
    with pytest.raises(AssertionError):
        list(late_pairs(rows))
