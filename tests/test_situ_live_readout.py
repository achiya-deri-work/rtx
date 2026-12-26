"""Check live readout accounting and guard against mutated training weights."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from benchmarks import report_situ_live_readout as report

trial = report.trial


def test_wall_clock_boundaries():
    doc = {
        "opt": "adamw",
        "setup_s": 1,
        "view_s": 0.1,
        "additional_bytes": 0,
        "peak_bytes": 100,
        "warm": {k: {"seconds": 0.2} for k in ("nv", "mx")},
        "loop_ms": 2350,
        "rows": [{"gpu_ms": 999, "train_ms": 1000, "nv_ms": 75, "mx_ms": 95}] * 2,
    }
    r = report.timing(doc)
    assert r["gpu_step_ms"] == pytest.approx(9.99)
    assert r["train_step_ms"] == 10
    assert r["host_us_per_step"] == 60
    assert r["printing_and_loop_ms"] == 10
    assert r["mx_targets_s"] == pytest.approx(3276800 / 1.095)
    assert r["nv_targets_s"] == pytest.approx(3276800 / 1.075)
    assert r["both_targets_s"] == pytest.approx(6553600 / 2.35)
    assert r["extra_pct"] == pytest.approx(100 * (1095 / 1075 - 1))
    doc["loop_ms"] = 2000
    with pytest.raises(AssertionError):
        report.timing(doc)


def test_grad_enabled_evaluation_does_not_accumulate_grads():
    p = nn.Parameter(torch.tensor(2.0))
    p.grad = torch.tensor(0.5)

    def objective(x):
        return p * x, p * x / 10

    values = trial.read(objective, torch.tensor([1.0, 3.0]))
    assert values == pytest.approx([4.0, 0.4])
    assert p.item() == 2 and p.grad.item() == 0.5


def test_wrong_geometry_rejected_before_copy():
    a = SimpleNamespace(batch=8, seq=512, experts=128)
    with pytest.raises(ValueError, match="32K"):
        trial.view(SimpleNamespace(layers=[None] * 4), a)
