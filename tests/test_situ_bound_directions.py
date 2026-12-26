"""Protect paired E32 counterfactuals and the attribution arithmetic."""

import csv
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from benchmarks import report_situ_bound_directions as report

study = report.study


def test_factorial_contrasts():
    out = report.contrasts({"mx_mx": 1, "mx_nv": 4, "nv_mx": 3, "nv_nv": 11})
    assert out["interaction"] == 5
    assert out["forward_with_mx_backward"] == 2
    assert out["forward_with_nv_backward"] == 7
    assert out["backward_with_mx_forward"] == 3
    assert out["backward_with_nv_forward"] == 8
    assert out["forward_average"] + out["backward_average"] == out["total"] == 10


@pytest.mark.parametrize("path", report.ARMS)
def test_crossed_graph_routing(path):
    @dataclass
    class Arm:
        graphs: tuple
        values: tuple
        opt: object

    calls = []
    work = object()
    arms = {}
    for mode, value in (("selected", 1), ("mx", 2)):
        opt = SimpleNamespace(
            params=[torch.zeros(1, dtype=torch.bfloat16) for _ in range(2)],
            banks=[
                SimpleNamespace(master=torch.tensor([value + 0.25])) for _ in range(2)
            ],
        )
        graphs = tuple(
            SimpleNamespace(replay=lambda k=(mode, i): calls.append(k))
            for i in range(3)
        )
        run = Arm(graphs, tuple(torch.tensor(value * 10 + i) for i in range(5)), opt)
        arms[mode] = [(work, run)]
    ((_, arm),) = study.paired(arms, path)
    fwd, bwd = path.split("_")
    for graph in arm.graphs:
        graph.replay()
    assert [x.item() for x in arms["mx"][0][1].opt.params] == [1.25, 1.25]
    assert calls == [
        ("selected", 0),
        ("mx", 0),
        (study.CONTROL[bwd], 1),
        ("selected", 2),
    ]
    assert arm.values[0] == (10 if fwd == "nv" else 20)
    # The Muon graph consumes the chosen weight derivatives from its own
    # addresses. dX and route gradients must follow the same backward.
    nv = arms["selected"][0][1]
    grads = (arm.values[1], nv.values[2], nv.values[3], arm.values[4])
    assert [g.item() for g in grads] == [
        i + (10 if bwd == "nv" else 20) for i in range(1, 5)
    ]


@pytest.mark.parametrize(
    "change", ["rng", "prediction", "missing", "finite", "seed", "data", "initial"]
)
def test_crossed_pair_rejects_corruption(change):
    root = report.ROOT / "4096"
    row = report.load(root / "731.json")
    ref = report.load(study.parent.ROOT / "4096" / "731.json")
    arm = row["nv_mx"]
    if change == "rng":
        arm["records"][-1]["rng"] = "bad"
    if change == "prediction":
        arm["history"][0][0] += 0.01
    if change == "missing":
        arm["records"].pop()
    if change == "finite":
        arm["records"][2]["native"][0] = float("nan")
    if change == "seed":
        row["seed"] += 1
    if change == "data":
        row["hashes"].reverse()
    if change == "initial":
        arm["init"] = "bad"
    with pytest.raises(AssertionError):
        list(report.scores(4096, 731, row, ref))


def test_scores_and_windows():
    with (report.ROOT / "scores.csv").open() as f:
        rows = [
            {
                **r,
                "step": int(r["step"]),
                "tokens": int(r["tokens"]),
                "seed": int(r["seed"]),
                "loss": float(r["loss"]),
                "accuracy_pct": float(r["accuracy_pct"]),
            }
            for r in csv.DictReader(f)
        ]
    assert len(rows) == 480
    pairs, summary = report.tables(rows)
    assert len(pairs) == 48 and len(summary) == 192
    for r in pairs:
        assert r["forward_average"] + r["backward_average"] == pytest.approx(r["total"])
    with pytest.raises(AssertionError):
        report.tables(rows[1:])


@pytest.mark.parametrize("change", ["device", "plans", "control", "sources"])
def test_bridge_checks(change):
    p = report.ROOT / "8192"
    meta = report.load(p / "setup.json")
    prior = report.load(p.parent.parent / "8192" / "setup.json")
    ref = report.load(p.parent.parent / "8192" / "731.json")
    report.check_setup(meta, prior, ref, 8192)
    if change == "control":
        meta["mx_mx"]["history"][49][0] += 0.125
    else:
        meta[change] = None
    with pytest.raises(AssertionError):
        report.check_setup(meta, prior, ref, 8192)
