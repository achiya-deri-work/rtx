"""State, timing and matched controls for E128 finish studies."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from benchmarks import report_situ_finish as study

job = study.job


def arm(nv, muon=True):
    model = nn.Module()
    model.layers = nn.ModuleList()
    for _ in range(4):
        layer = nn.Module()
        layer.mlp = nn.Linear(4, 4, bias=False)
        if nv:
            for key in ("gu_peak", "down_peak"):
                layer.mlp.register_buffer(key, torch.ones(1))
        model.layers.append(layer)
    params = list(model.parameters())
    opt = SimpleNamespace(muon=muon, params=params, state=lambda: iter(params))
    return SimpleNamespace(init="same", model=model, opt=opt)


def test_reject_different_state_or_shared_storage():
    a, b = arm(True), arm(False)
    assert len(job.connections(a, b)) == 4
    with pytest.raises(AssertionError):
        job.connections(a, arm(False, False))
    with pytest.raises(AssertionError):
        job.connections(a, a)
    b.opt.params.reverse()
    with pytest.raises(AssertionError):
        job.connections(a, b)
    b.opt.params.reverse()
    b.model.register_buffer("unknown", torch.ones(3))
    with pytest.raises(AssertionError):
        job.connections(a, b)


def branch(basis):
    def score(step, loss):
        return {"step": step, "native": [loss, 0.79], "bf16": [loss - 0.01, 0.80]}

    time = basis == "time"
    prefix = 3300 if time else 2936
    stop = prefix + 64
    end = stop + 20 if time else stop
    mx = {
        "fixed": [
            {"ms": 100000, "step": 3000, "native": [0.5, 0.81], "bf16": [0.49, 0.82]}
        ]
        * 30
    }
    nv = {"fixed": [score(3000, 0.53)] * 30}
    start = 97500 if time else 75000
    row = {
        "basis": basis,
        "refstep": 3000,
        "prefix": prefix,
        "target_ms": 100000,
        "start_ms": start,
        "copy_ms": 2,
        "tail_ms": 2498,
        "ms": start + 2500,
        "control_ms": start + (2500 if time else 1900),
        "control": score(end, 0.53),
        "same": score(stop, 0.53),
        "readout": [0.52, 0.795],
        "same_eval": [0.52, 0.795],
        "finish": score(stop, 0.515),
        "history": [[0.52, 0.8, 0.9]] * 64,
    }
    return row, {prefix: start, stop: start + 1900, end: row["control_ms"]}, mx, nv


@pytest.mark.parametrize("basis", ["data", "time"])
@pytest.mark.parametrize(
    "key",
    [
        "history",
        "finish",
        "ms",
        "copy_ms",
        "start_ms",
        "target_ms",
        "control",
        "readout",
    ],
)
def test_branch_must_prove_matched_work(basis, key):
    row, t, mx, nv = branch(basis)
    study.check_branch(row, t, mx, nv, 3000, basis)
    row = deepcopy(row)
    if key == "history":
        row[key].pop()
    elif key in ("control", "finish"):
        row[key]["step"] += 1
    elif key == "readout":
        row[key][0] = float("nan")
    else:
        row[key] += 1
    with pytest.raises((AssertionError, KeyError)):
        study.check_branch(row, t, mx, nv, 3000, basis)


def test_effects_separate_scoring_from_learning_and_use_seed_as_unit():
    all_rows = []
    for seed in study.metric.SEEDS:
        rows = []
        for basis in ("data", "time"):
            row, _, mx, _ = branch(basis)
            row["finish"]["native"][0] += 0.001 * (seed - 712)
            for n in study.LATE:
                row["refstep"] = n
                rows.extend(
                    study.points({"seed": seed, "opt": "muon", "rows": [row]}, mx)
                )
        effects = list(study.by_seed(rows))
        for r in effects:
            assert r["readout_effect_loss"] == pytest.approx(-0.01)
            assert r["training_effect_loss"] == pytest.approx(
                -0.005 + 0.001 * (seed - 712)
            )
            assert r["readout_effect_loss"] + r[
                "training_effect_loss"
            ] == pytest.approx(r["overall_loss"])
            assert r["readout_effect_accuracy"] == pytest.approx(0.5)
        all_rows.extend(rows)
    summary = list(study.summarize(all_rows, [0.016, 0.03]))
    gates = {r["recipe"]: r for r in summary if r["passes"] is not None}
    assert set(gates) == {"nv", "readout", "finish"}
    assert gates["finish"]["loss_sd"] == pytest.approx(0.001)
    assert gates["finish"]["loss_bound"] > 0.016
    assert not gates["finish"]["passes"]
    assert gates["finish"]["accuracy_limit"] == -3


@pytest.mark.parametrize("opt", ["muon", "adamw"])
def test_uninterrupted_bounds_match_original_report(opt):
    import csv

    with (job.inline.ROOT / "summary.csv").open() as stream:
        original = next(
            row
            for row in csv.DictReader(stream)
            if row["opt"] == opt
            and row["basis"] == "data"
            and row["window"] == "end"
            and row["view"] == "native"
        )
    rows = []
    for seed in study.metric.SEEDS:
        ref = study.metric.load(job.control.ROOT / opt / f"mx{seed}.json")
        doc = study.metric.load(job.ROOT / opt / f"finish{seed}.json")
        rows.extend(study.points(doc, ref))
    margins = study.metric.load(job.control.ROOT / opt / "margins.json")
    candidate = next(
        r
        for r in study.summarize(rows, margins)
        if r["passes"] is not None and r["recipe"] == "nv"
    )
    for new, old in [
        ("loss_bound", "loss_upper"),
        ("accuracy_bound", "accuracy_lower"),
        ("loss_limit", "loss_margin"),
    ]:
        assert candidate[new] == pytest.approx(float(original[old]), abs=1e-12)
    # The original margin is positive. The limit is a signed lower bound.
    assert candidate["accuracy_limit"] == pytest.approx(
        -float(original["accuracy_margin"]), abs=1e-12
    )
    assert str(candidate["passes"]) == original["within_margins"]
