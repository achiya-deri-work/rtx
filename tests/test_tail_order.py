"""Verify example permutations, readout independence and paired comparisons."""

import numpy as np
import pytest
import torch

from benchmarks import report_tail_order as report
from benchmarks import tail_order as study


def test_order():
    unique = set()
    for seed in report.SEEDS:
        p = study.permutation(seed)
        assert np.array_equal(p, study.permutation(seed))
        unique.add(p.tobytes())
        for n in (4500, 4829, study.h.schedule("pre", seed)[4500], 4900):
            assert np.array_equal(np.sort(p[: 16 * n]), np.arange(16 * n))
    assert len(unique) == 4


def test_same_labels(monkeypatch):
    monkeypatch.setattr(study.h, "MAX", 2)
    monkeypatch.setattr(study, "permutation", lambda seed: np.arange(31, -1, -1).copy())
    t = torch.arange(32 * 513).reshape(2, 16, 513)
    shuffled = study.shuffled(t, 713)
    assert shuffled[0, 0].equal(t[-1, -1])
    assert shuffled[..., 1:].equal(shuffled[..., :-1] + 1)
    with pytest.raises(ValueError, match="geometry"):
        study.shuffled(t[:, :, :512], 713)


def test_live_readout(monkeypatch):
    model = torch.nn.Linear(3, 5)
    monkeypatch.setattr(study.study, "_configure", lambda m, a: m)
    view = study.mx_view(model)
    assert not view.training and model.training
    with torch.no_grad():
        model.weight.fill_(9)
        assert view.weight.eq(9).all()
    monkeypatch.setattr(study.study, "_configure", lambda m, a: torch.nn.Linear(3, 5))
    with pytest.raises(ValueError, match="copied"):
        study.mx_view(model)


def test_estimates(monkeypatch):
    def group(value):
        return {
            n: {
                "native": {"loss": value + n},
                "mx": {"loss": value + n - 1},
                "common": {"loss": value + n - 2},
            }
            for n in (1, 2, 3, 4, 5)
        }

    monkeypatch.setattr(report.base, "WINDOW", (1, 2, 3, 4, 5))
    new = {
        (s, a): group(3 if a == "pre" else 1) for s in report.SEEDS for a in report.ARMS
    }
    old = {
        (s, a): group(5 if a == "pre" else 1) for s in report.SEEDS for a in report.ARMS
    }
    rows = report.contrast(new, old, "pre", "native", "loss")
    assert {r["contrast"]: r["mean"] for r in rows} == {
        "change_in_gap": -2,
        "vs_control": 2,
    }
    rows = report.contrast(new, old, "pre", "mx", "loss")
    assert {r["contrast"]: r["mean"] for r in rows} == {
        "vs_control": 2,
        "vs_own_native": -1,
    }
