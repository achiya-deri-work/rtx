"""Protect gradient assignments and within-seed precision contrasts."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from benchmarks import report_situ_bound_gradients as report

study = report.study


@pytest.mark.parametrize("key", report.PATHS)
def test_exact_gradient_consumers(key):
    @dataclass
    class Arm:
        graphs: tuple
        values: tuple
        opt: object

    work = object()
    calls = []
    arms = {}
    for mode, offset in (("selected", 0), ("mx", 10)):
        opt = SimpleNamespace(params=[], banks=[])
        values = tuple(torch.tensor(offset + i) for i in range(6))
        graphs = tuple(
            SimpleNamespace(replay=lambda tag=(mode, i): calls.append(tag))
            for i in range(3)
        )
        arms[mode] = [(work, Arm(graphs, values, opt))]
    ((_, arm),) = study.select(arms, key)
    for graph in arm.graphs:
        graph.replay()
    assert calls == [
        ("selected", 0),
        ("mx", 0),
        ("selected", 1),
        ("mx", 1),
        ("selected", 2),
    ]
    nv = arms["selected"][0][1]
    assert arm.opt is nv.opt
    expected = [0, 1, 2, 3, 4, 5]
    for name, positions in (("input", [1]), ("weight", [2, 3]), ("route", [4])):
        if key in ("all", name):
            for i in positions:
                expected[i] += 10
    assert [v.item() for v in arm.values] == expected
    assert [v.item() for v in nv.values[2:4]] == expected[2:4]


def cohort(tokens=8192, seed=731):
    return [
        report.load(root / str(tokens) / f"{seed}.json")
        for root in (report.ROOT, study.parent.ROOT, study.cross.ROOT)
    ]


@pytest.mark.parametrize(
    "field", ["rng", "norm", "hashes", "seed", "step", "nan", "duplicate"]
)
def test_reject_unpaired(field):
    trial, ref, mixed = cohort()
    arm = trial["weight"]
    if field == "rng":
        arm["records"][-1]["rng"] = "bad"
    elif field == "norm":
        arm["history"][0][-1] += 0.1
    elif field == "hashes":
        trial["hashes"].reverse()
    elif field == "seed":
        trial["seed"] += 1
    elif field == "step":
        arm["records"].pop()
    elif field == "nan":
        arm["records"][2]["common"][0] = float("nan")
    elif field == "duplicate":
        trial["route"] = trial["input"]
    with pytest.raises(AssertionError):
        list(report.scores(8192, 731, trial, ref, mixed))


def test_bridge_and_pairing():
    trial, ref, mixed = cohort()
    meta = report.load(report.ROOT / "8192/setup.json")
    prior = report.load(study.cross.ROOT / "8192/setup.json")
    report.check_setup(meta, prior, ref, mixed, 8192)
    meta["all"]["history"][25][0] += 1
    with pytest.raises(AssertionError):
        report.check_setup(meta, prior, ref, mixed, 8192)
    rows = list(report.scores(8192, 731, trial, ref, mixed))
    assert len(rows) == 100
    for i in [0, 1]:
        row = rows[i]
        assert row["loss"] == ref["selected"]["records"][0][row["view"]][0]


def test_windows():
    rows = [
        r
        for t in report.cross.audit.POOLS
        for s in study.adam.SEEDS
        for r in report.scores(t, s, *cohort(t, s))
    ]
    pairs, summary = report.tables(rows)
    assert len(rows) == 600 and len(pairs) == 360 and len(summary) == 120
    assert all(r["delta"] == 0 for r in pairs if r["path"] == "none")
    example = next(
        r
        for r in pairs
        if r["first"] == 800
        and r["path"] == "route"
        and r["metric"] == "loss"
        and r["view"] == "native"
    )
    trial, ref, _ = cohort(example["tokens"], example["seed"])
    assert example["delta"] == pytest.approx(
        sum(
            a["native"][0] - b["native"][0]
            for a, b in zip(
                trial["route"]["records"][-3:],
                ref["selected"]["records"][-3:],
                strict=True,
            )
        )
        / 3
    )
    with pytest.raises(AssertionError):
        report.tables(rows[:-1])


def test_regenerate(tmp_path):
    from benchmarks import plot_situ_bound_gradients as dashboard

    out = tmp_path / "gradients"
    out.mkdir()
    (tmp_path / "directions").symlink_to(
        study.cross.ROOT.resolve(), target_is_directory=True
    )
    for t in report.cross.audit.POOLS:
        (out / str(t)).symlink_to(
            (report.ROOT / str(t)).resolve(), target_is_directory=True
        )
    report.report(out)
    dashboard.render(out)
    for name in (
        "scores.csv",
        "sensitivity.csv",
        "pairs.csv",
        "summary.csv",
        "index.html",
    ):
        assert (out / name).read_bytes() == (report.ROOT / name).read_bytes()


def test_archive_relocation_preserves_source_check():
    _, ref, mixed = cohort()
    meta = report.load(report.ROOT / "8192/setup.json")
    prior = report.load(study.cross.ROOT / "8192/setup.json")
    sources = meta["sources"]["gradients"]
    name = next(k for k in sources if k.endswith(".py"))
    moved = "/other/checkout/benchmarks/train_situ_bound_gradients.py"
    sources[moved] = sources.pop(name)
    report.check_setup(meta, prior, ref, mixed, 8192)
    sources[moved] = "00" * 32
    with pytest.raises(AssertionError):
        report.check_setup(meta, prior, ref, mixed, 8192)
