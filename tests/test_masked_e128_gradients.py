"""Logical derivative switches and audit of the saved E128 replay."""

import json

import numpy as np
import pytest
import torch

from benchmarks import report_e128_vo as report
from benchmarks.trace_masked_e128 import VWeight


@pytest.mark.parametrize("select", [False, True])
def test_only_v_rows_change(select):
    w = torch.randn(2304, 4, dtype=torch.bfloat16, requires_grad=True)
    native, value = VWeight.apply(w, torch.tensor(select))
    assert torch.equal(native, w) and torch.equal(value, w[1536:])
    (grad,) = torch.autograd.grad(
        (native, value), w, (torch.ones_like(w), torch.full_like(value, 3))
    )
    assert (grad[:1536] == 1).all()
    assert (grad[1536:] == (3 if select else 1)).all()


@pytest.mark.parametrize("norms,expected", [([1, 4, 1], 0), ([1, 1, 2], 1)])
def test_length_and_direction(norms, expected):
    metrics = report.metrics(np.array(norms, dtype=np.float64).reshape(1, 1, 1, 3))
    assert metrics["direction_fraction"] == pytest.approx(expected)


def test_reports(tmp_path):
    report.summarize(out=tmp_path)
    for p in (*report.DEST.glob("*.csv"), report.DEST / "index.html"):
        assert p.read_bytes() == (tmp_path / p.name).read_bytes()


@pytest.mark.parametrize("fault", ["cross_gradient", "history", "switch"])
def test_reject_unmatched(tmp_path, fault):
    with np.load(report.DEST / "muon741.npz", allow_pickle=False) as saved:
        data = saved["data"]
        meta = json.loads(str(saved["metadata"]))
    if fault == "cross_gradient":
        data[0, 5, 0, 0, 24, 2] = 1
    elif fault == "history":
        meta["logs"][1]["o_dx"][0] += 1
    else:
        meta["flags"]["v_dw"][0] = True
    path = tmp_path / "perturbed.npz"
    np.savez(path, metadata=json.dumps(meta), data=data)
    with pytest.raises(AssertionError):
        report.load(path, "muon", 741)
