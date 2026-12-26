"""Guard matched precision comparisons and temporary changes to live parameters."""

import itertools
from types import SimpleNamespace

import pytest
import torch

from benchmarks import report_situ_average as report
from benchmarks import train_situ_average as trial


@pytest.mark.parametrize("end", trial.study.LATE)
def test_snapshot_spacing(end):
    steps = trial.schedule(end)
    assert steps[0] == end - 56 and steps[-1] == end and len(steps) == 8
    assert all(b - a == 8 for a, b in itertools.pairwise(steps))


def test_masters_preserve_model_order():
    m = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
    opt = SimpleNamespace(
        params=list(m.parameters()),
        ordinary=[(m.bias, m.bias.float())],
        embedded=[],
        banks=[(m.weight, m.weight.float(), None)],
    )
    a, b = trial.masters(opt)
    assert a is opt.banks[0][1] and b is opt.ordinary[0][1]
    opt.embedded.append(opt.banks[0])
    with pytest.raises(AssertionError):
        trial.masters(opt)


def test_master_mean_refresh_and_rollback(monkeypatch):
    model = torch.nn.Module()
    layer = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    mlp = layer.mlp = torch.nn.Module()
    mlp.publish = True
    for name, pname in (("gate_up", "gu_peak"), ("down", "down_peak")):
        setattr(mlp, name, torch.nn.Parameter(torch.ones(2, 128, dtype=torch.bfloat16)))
        mlp.register_buffer(pname, torch.ones(2, dtype=torch.bfloat16))
    model.tie = mlp.down
    model.alpha = torch.nn.Parameter(torch.zeros(3))
    before = [p.detach().clone() for p in model.parameters()]
    samples = [
        [
            torch.full_like(p, dtype=torch.float32, fill_value=i + j + 0.033)
            for j, p in enumerate(before)
        ]
        for i in range(8)
    ]
    sums = [torch.empty_like(p) for p in samples[0]]
    torch._foreach_copy_(sums, samples[0])
    for item in samples[1:]:
        torch._foreach_add_(sums, item)

    def clock(fn):
        fn()
        return 1

    monkeypatch.setattr(trial, "timed", clock)
    with (
        pytest.raises(RuntimeError, match="interrupt"),
        trial.averaged(model, sums, []),
    ):
        for p, group in zip(
            model.parameters(), zip(*samples, strict=True), strict=True
        ):
            torch.testing.assert_close(p, torch.stack(group).mean(0).to(p.dtype))
        assert torch.equal(mlp.gu_peak, mlp.gate_up.amax(1))
        assert torch.equal(mlp.down_peak, mlp.down.amax(1))
        assert model.tie is mlp.down
        raise RuntimeError("interrupt")
    trial.study.job.equal(before, model.parameters())
    assert torch.all(mlp.gu_peak == 1) and torch.all(mlp.down_peak == 1)


def test_paired_change_discounts_shared_gain():
    def data(base, delta):
        rows = []
        for step in report.metric.LATE:

            def readings(change, base=base):
                return {view: [base + change, 0.5 - change] for view in report.VIEWS}

            rows.append(
                {"step": step, "original": readings(0), "average": readings(delta)}
            )
        return {"opt": "muon", "seed": 711, "rows": rows}

    p = list(report.points({"nv": data(0.6, -0.02), "mx": data(0.57, -0.015)}))
    rows = list(report.by_seed(p))
    assert len(rows) == 8
    for row in rows:
        if row["metric"] == "loss":
            assert row["gap_original"] == pytest.approx(0.03)
            assert row["gap_average"] == pytest.approx(0.025)
            assert row["gap_change"] == pytest.approx(-0.005)
        else:
            assert row["gap_change"] == pytest.approx(0.5)


def test_bounds_account_for_between_seed_variation():
    rows = [
        {"seed": s, "loss": 0.003, "accuracy_pp": -0.03} for s in report.metric.SEEDS
    ]
    assert report.bounds(rows, [0.01, 0.001], "average")["passes"]
    rows[2]["accuracy_pp"] = -0.2
    assert not report.bounds(rows, [0.01, 0.001], "average")["passes"]
    rows[2]["accuracy_pp"] = -0.03
    rows[0]["loss"] = 0.012
    assert not report.bounds(rows, [0.01, 0.001], "average")["passes"]


def test_earlier_stop_needs_both_metrics_and_includes_averaging_cost():
    def row(step, loss, acc):
        return {
            "step": step,
            "train_ms": step * 8,
            "original": {"native": [0.6, 0.8]},
            "average": {"native": [loss, acc]},
            "collect_ms": [0.2] * 8,
            "publish_ms": 1.5,
        }

    doc = {
        "opt": "muon",
        "key": "nv",
        "seed": 711,
        "rows": [row(2600, 0.59, 0.79), row(2700, 0.61, 0.81), row(3000, 0.59, 0.81)],
    }
    result = report.earlier_stop(doc)
    assert result["first_step"] == 3000 and result["first_gpu_ms"] == pytest.approx(
        24003.1
    )
    doc["rows"][-1]["average"]["native"][1] = 0.795
    assert report.earlier_stop(doc)["first_step"] is None


@pytest.mark.parametrize("key", report.KEYS)
def test_archive_rejects_changes_to_training_or_evaluation(key):
    path = trial.reference("muon", key, 711)
    raw = report.metric.load(path)
    digest = report.baseline.signature(path)
    record = report.metric.load(trial.ROOT / "muon" / f"{key}711.json")
    report.audit(record, key, raw, digest)
    row = record["rows"][0]
    for obj, k, value in (
        (row["samples"], 0, 2500),
        (row["original"]["native"], 0, 0.5),
        (row["average"]["bf16"], 1, 1.2),
        (record["history"][151], 2, 123.4),
        (row["collect_ms"], -1, 0),
        (record["counts"], "bytes", 1),
    ):
        original = obj.get(k) if isinstance(obj, dict) else obj[k]
        obj[k] = value
        with pytest.raises(AssertionError):
            report.audit(record, key, raw, digest)
        if original is None:
            del obj[k]
        else:
            obj[k] = original


def test_paired_endpoint_matches_previous_unaveraged_control():
    import csv

    for opt in ("muon", "adamw"):
        rows = []
        for seed in report.metric.SEEDS:
            pair = {}
            for key in report.KEYS:
                ref = report.metric.load(trial.reference(opt, key, seed))
                pair[key] = {
                    "opt": opt,
                    "seed": seed,
                    "rows": [
                        {"step": r["step"], "original": r, "average": r}
                        for r in ref["fixed"][-5:]
                    ],
                }
            rows.extend(report.points(pair))
        limits = report.metric.load(trial.control.ROOT / opt / "margins.json")
        gate = next(report.endpoints(list(report.by_seed(rows)), limits))
        with (trial.study.ROOT / "summary.csv").open() as f:
            previous = next(
                row
                for row in csv.DictReader(f)
                if row["opt"] == opt
                and row["recipe"] == "nv"
                and row["basis"] == "data"
                and row["window"] == "end"
            )
        assert gate["loss_bound"] == pytest.approx(float(previous["loss_bound"]))
        assert gate["accuracy_pp_bound"] == pytest.approx(
            float(previous["accuracy_bound"])
        )
        assert gate["passes"] == (previous["passes"] == "True")


def test_transfer_comparison_checks_unaveraged_readout_and_weight_identity():
    pair = {
        k: report.metric.load(trial.ROOT / "adamw" / f"{k}712.json")
        for k in report.KEYS
    }
    rows = list(report.transfer_points(pair))
    assert len(rows) == 20
    for r in rows:
        assert r["native_gap"] == pytest.approx(
            r["readout_component"] + r["training_component"]
        )
    held = pair["nv"]["transfer"]["scores"]
    saved = held[1]["weights"]
    held[1]["weights"] = held[0]["weights"]
    with pytest.raises(AssertionError):
        list(report.transfer_points(pair))
    held[1]["weights"] = saved
    held[0]["mx"][0] += 1e-4
    with pytest.raises(AssertionError):
        list(report.transfer_points(pair))
