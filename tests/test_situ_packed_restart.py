"""Exercise packed update boundaries, fault handling and the paired audit."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import report_situ_packed_restart as report
from benchmarks import situ_packed_state as state


def test_rounded_peak_and_step():
    master = torch.tensor([0.0, -1.00001, 0.5])
    fields = {
        "step": torch.tensor(12.0),
        "dense/step": torch.tensor(12.0),
        "bank/master": master,
        "bank/pending": torch.tensor([1.0]),
        "bank/outer": torch.tensor([1 / 768]),
    }
    state.validate(fields, 12)
    for name, v in (
        ("bank/outer", 1 / 2000),
        ("bank/pending", 1.01),
        ("bank/master", float("nan")),
        ("dense/step", 11),
    ):
        with pytest.raises(ValueError):
            state.validate({**fields, name: torch.tensor([v])}, 12)


def test_recover_failure_and_empty():
    sent = []
    w = SimpleNamespace(
        master=torch.tensor([float("inf")]),
        outer=torch.tensor([1.0]),
        next=torch.tensor([0.0]),
        violation=torch.tensor([1]),
        encode=sent.append,
    )
    with pytest.raises(FloatingPointError):
        state.recover(w)
    assert w.violation.item() == 1 and not sent
    w.master.zero_()
    state.recover(w)
    assert w.outer.item() > 0 and w.next.item() > 0 and not w.violation.item()
    assert sent[0].dtype == torch.bfloat16 and sent[0].item() == 0
    w.master.fill_(-2.00001)
    state.recover(w)
    assert torch.equal(w.next, torch.tensor([2.0]))
    assert torch.equal(w.outer, w.next * (1 / 768))
    assert sent[1].item() == -2


def test_recovery_stays_flagged_if_encode_fails():
    def fail(_):
        raise RuntimeError("encode failed")

    w = SimpleNamespace(
        master=torch.ones(1),
        outer=torch.tensor([1.0]),
        next=torch.tensor([0.0]),
        violation=torch.tensor([True]),
        encode=fail,
    )
    with pytest.raises(RuntimeError, match="encode failed"):
        state.recover(w)
    assert w.violation.item()


def test_pairing_units():
    ordered = []
    for seed in report.control.SEEDS:
        for i in report.LATE:
            r = {
                "step": i,
                "seed": seed,
                "baseline_loss": 1.0,
                "baseline_accuracy": 0.8,
            }
            for key in report.VIEWS:
                r[f"{key}_loss"] = 1.0001 if i == 3000 else 1.01
                r[f"{key}_accuracy"] = 0.7999
            ordered.append(r)
    late, end, *_ = report.summary("muon", ordered, [0.001, 0.001])
    assert late["loss_delta"] == pytest.approx(0.00802)
    assert end["pass"] and end["accuracy_delta"] == pytest.approx(-0.01)
    ordered[-1]["native_loss"] += 0.02
    late, end, *_ = report.summary("muon", ordered, [0.001, 0.001])
    assert not end["pass"] and end["loss_bound"] > end["loss_delta"]


@pytest.mark.parametrize("opt", ["adamw", "muon"])
def test_packed_restart_audit(opt):
    folder = report.task.ROOT
    d = report.load(folder / f"{opt}711.json")
    mx = report.audit(d, opt, 711)
    d["rows"][0]["step"] += 100
    with pytest.raises(AssertionError):
        report.audit_pair(d, mx)
    d["rows"][0]["step"] -= 100
    d["history"][100][2] += 1
    with pytest.raises(AssertionError):
        report.audit(d, opt, 711)


def test_report_reproduces_frozen_limits(tmp_path):
    root = report.task.ROOT
    for opt in ("adamw", "muon"):
        for seed in report.control.SEEDS:
            name = f"{opt}{seed}.json"
            (tmp_path / name).write_bytes((root / name).read_bytes())
    report.report(tmp_path)
    for file in ("scores.csv", "summary.csv", "timing.csv", "restart.csv"):
        assert (root / file).read_bytes() == (tmp_path / file).read_bytes()
