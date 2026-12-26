"""Regression tests for the E128 fixed-data and timing checks."""

import copy

import pytest

from benchmarks import report_situ_last_forward as report
from benchmarks.compare_situ_last_forward import summary

trial = report.experiment
ctl = trial.control


def pair(monkeypatch):
    def point(n):
        return {
            "step": n,
            "refstep": n,
            "ms": n - 100,
            "native": [0.8, 0.72],
            "bf16": [0.79, 0.73],
        }

    def stream(corpus, seed, steps):
        return f"seed{seed}-step{steps}"

    monkeypatch.setattr(report, "stream_hash", stream)
    mx = {
        "seed": 713,
        "opt": "muon",
        "params": 165584904,
        "experts": 128,
        "device": "gpu1",
        "tokens": 32768,
        "torch": "2.15.0+cu132",
        "zero": [13, 0.003],
        "step": 3000,
        "arm": "mx",
        "data": stream(None, 713, 3000),
        "validation": stream(None, 713, 0),
        "consumed": stream(None, 713, 3000),
        "init": "digest",
        "protocol": ctl.signature(ctl.ROOT / "protocol.md"),
        "history": [[1, 0.5, 1]] * 3000,
        "fixed": [point(i) for i in range(100, 3100, 100)],
        "budget": [],
    }
    counts = dict(trial.FORWARDS, **dict.fromkeys(trial.ROLES, 4), bytes=trial.REMOVED)
    counts.update({k: 4 for k in ctl.study._READERS if "situ_" in k})
    out = dict(
        copy.deepcopy(mx),
        arm="publish",
        recipe="last",
        independent_norms=True,
        reference=ctl.signature(ctl.REFERENCE),
        study=ctl.signature(trial.ROOT / "protocol.md"),
        compiled=counts,
        history=[[1.1, 0.4, 1]] * 3000,
        budget=[point(i) for i in report.metric.LATE],
        intervals=[[i, 100] for i in range(200, 3100, 100)],
        ids_bytes=4516 * 64 * 513 * 8,
        peak_bytes=1000,
        resident_bytes=900,
    )
    return out, mx, dict(mx, recipe="nv")


def test_audit_keeps_compiled_hybrid(monkeypatch):
    out, mx, base = pair(monkeypatch)
    assert report.audit(out, mx, base) is out


@pytest.mark.parametrize(
    "field",
    [
        "mx_qkv",
        "nv_o",
        "routed",
        "bytes",
        "stream",
        "timing",
        "device",
        "native",
        "same",
    ],
)
def test_audit_rejects_changed_controls(monkeypatch, field):
    out, mx, base = pair(monkeypatch)
    if field in out["compiled"]:
        out["compiled"][field] -= 1
    elif field == "stream":
        out["consumed"] = "other"
    elif field == "timing":
        out["budget"][1]["ms"] *= 1.01
    elif field == "device":
        out["device"] = "other"
    elif field == "native":
        out["fixed"][4]["native"][1] = float("nan")
    else:
        out["history"] = base["history"]
    with pytest.raises(AssertionError):
        report.audit(out, mx, base)


def test_interleaved_paired_ratios():
    record = {
        "opt": "adamw",
        "control": "inline",
        "groups": [{"inline": [30] * 4, "publish": [31] * 4}] * 3
        + [{"inline": [30] * 4, "publish": [29] * 4}],
        "phase_ms": {"inline": [[9, 14, 7]] * 16, "publish": [[10, 14, 7]] * 16},
    }
    row = summary(record)
    assert row["speed"] == pytest.approx(30 / 31)
    assert row["group4"] == pytest.approx(30 / 29)
    assert row["last_forward_ms"] == 10 and row["control_forward_ms"] == 9


def test_cross_uses_weights_and_graph_in_correct_order():
    data = {
        "opt": "muon",
        "seed": 711,
        "cross": [
            {
                "step": 2600,
                "native": {"inline": [0.61, 0.82], "publish": [0.60, 0.83]},
                "exchanged": {"inline": [0.58, 0.80], "publish": [0.65, 0.79]},
            }
        ],
    }
    loss, acc = report.cross_rows(data)
    assert loss["readout_on_nv"] == pytest.approx(0.04)
    assert loss["training_with_nv_readout"] == pytest.approx(-0.03)
    assert acc["readout_on_mixed"] == pytest.approx(3)
    assert acc["training_with_mixed_readout"] == pytest.approx(4)
    for row in (loss, acc):
        assert row["native_change"] == pytest.approx(
            row["training_with_nv_readout"] + row["readout_on_mixed"]
        )


def test_exchanged_restores_nonpersistent_maxima_and_aliases():
    import torch

    from benchmarks.compare_situ_last_forward import exchanged

    def setup(value):
        net = torch.nn.Linear(2, 3, bias=False)
        net.register_buffer("peak", torch.tensor([value]), persistent=False)
        net.weight.data.fill_(value)
        net.tied = net.weight
        return net

    a, b = setup(1), setup(2)
    ptr = a.weight.data_ptr()
    with pytest.raises(RuntimeError), exchanged(a, b):
        assert a.weight.data_ptr() == ptr and a.weight is a.tied
        assert a.peak.item() == 2 and b.peak.item() == 1 and a.weight.eq(2).all()
        raise RuntimeError("abort eval")
    assert a.weight.data_ptr() == ptr and a.weight.eq(1).all() and b.weight.eq(2).all()
    assert a.peak.item() == 1 and b.peak.item() == 2


def replay_sample(monkeypatch):
    from benchmarks import compare_situ_last_forward as timing

    last, _, inline = pair(monkeypatch)
    last["seed"] = inline["seed"] = 711
    common = {
        k: last[k]
        for k in (
            "device",
            "seed",
            "opt",
            "experts",
            "params",
            "tokens",
            "validation",
            "init",
            "torch",
            "study",
            "reference",
        )
    }
    inline["history"] = [[1, 0.5, 1]] * 3000
    keys = ("inline", "publish")
    records = {"inline": inline, "publish": last}
    sample = {
        **common,
        "data": ctl.study.load(ctl.REFERENCE)["data"],
        "control": "inline",
        "steps": 524,
        "gap_s": 4,
        "repeats": 32,
        "reverse": True,
        "orders": [k.translate(str.maketrans("AB", "BA")) for k in timing.job.ORDERS],
        "groups": [{k: [30.0, 31.0, 30.0, 31.0] for k in keys} for _ in range(4)],
        "phase_ms": {k: [[10.0, 14.0, 6.0]] * 16 for k in keys},
        "history": {k: records[k]["history"][:524] for k in keys},
        "counts": {k: dict(last["compiled"]) for k in keys},
        "checks": [{"step": i} for i in (12, 140, 268, 396, 524)],
        "cross": [
            {
                "step": i,
                "native": {k: [0.8, 0.72] for k in keys},
                "exchanged": {k: [0.8, 0.72] for k in keys},
            }
            for i in report.metric.LATE
        ],
    }
    return sample, records


@pytest.mark.parametrize(
    "what", ["orders", "history", "cross", "partial", "timing", "native", "precision"]
)
def test_interleaving_audit(monkeypatch, what):
    from benchmarks.compare_situ_last_forward import verify

    sample, records = replay_sample(monkeypatch)
    verify(sample, records)
    if what == "orders":
        sample["orders"][0] = "ABBABAAB"
    elif what == "history":
        sample["history"]["publish"][-1] = [1, 0.5, 1]
    elif what == "cross":
        sample["cross"][2]["exchanged"]["publish"][0] = float("nan")
    elif what == "partial":
        sample["cross"].pop()
    elif what == "native":
        sample["cross"][1]["native"]["inline"][0] += 0.001
    elif what == "precision":
        sample["counts"]["publish"]["mx_qkv"] = 4
    else:
        sample["groups"][0]["inline"].pop()
    with pytest.raises(AssertionError):
        verify(sample, records)


def test_leave_one_seed_out_keeps_budgets_separate():
    keys = ("native_loss", "bf16_loss", "native_accuracy", "bf16_accuracy")
    rows = [
        dict(
            dict.fromkeys(keys, (seed - 710) * factor),
            seed=seed,
            opt="muon",
            basis=basis,
        )
        for seed in (711, 712, 713)
        for factor, basis in ((1, "data"), (-2, "time"))
    ]
    result = list(report.omit_seed(rows))
    assert [r["native_loss"] for r in result] == [2.5, 2, 1.5, -5, -4, -3]
    with pytest.raises(AssertionError):
        list(report.omit_seed(rows[:-1]))


def test_crossover_does_not_extend_original_timing_window():
    from benchmarks.compare_situ_last_forward import snapshot_timing

    history = [[1, 2, 3]] * 524
    phases = [[1, 2, 3]] * 16
    pair = {"history": {"publish": history}, "phase_ms": {"publish": phases}}
    snapshot_timing(pair)
    history.extend([[4, 5, 6]] * 2476)
    phases.append([4, 5, 6])
    assert len(pair["history"]["publish"]) == 524
    assert len(pair["phase_ms"]["publish"]) == 16
