"""Audit E32 clip timing, parameter group coverage and matched seeds."""

import pytest

from benchmarks import report_situ_bound_clip as report

task = report.study


def test_schedule():
    assert task.limit(100) == 1 and task.limit(101) == 1.5
    h = [[0, 0, 2.0]] * 100 + [[0, 0, 0.4], [0, 0, 1.1], [0, 0, 0.8]]
    assert task.unchanged_steps(h) == 102
    assert task.unchanged_steps(h[:101]) == 101
    assert report.reduction(0.1, 1.0) == 0
    assert report.reduction(2, 1.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        task.family("layers.2.mlp.gate_up")


@pytest.mark.parametrize("bad", ["source", "plan", "warm", "limit"])
def test_metadata(bad):
    p = report.ROOT / "4096"
    meta = report.load(p / "setup.json")
    prior = report.load(p.parent.parent / "4096" / "setup.json")
    meta[{"plan": "plans", "source": "sources"}.get(bad, bad)] = None
    with pytest.raises(AssertionError):
        report.check_setup(meta, prior, 4096)


@pytest.mark.parametrize(
    "field", ["group", "squared", "rng", "history", "clip", "init", "state", "score"]
)
def test_corruption(field):
    arm = report.load(report.ROOT / "8192" / "731.json")["selected"]
    ref = report.load(report.ROOT.parent / "8192" / "731.json")["selected"]
    if field == "group":
        arm["groups"]["embedding"].append(arm["groups"]["router"][0])
    if field == "squared":
        arm["squared"]["qkv"][64] += 1
    if field == "rng":
        arm["records"][-1]["rng"] = "00" * 32
    if field == "history":
        arm["history"][arm["first_clip"] - 1][1] += 0.01
    if field == "clip":
        arm["first_clip"] += 1
    if field == "init":
        arm["init"] = "00" * 32
    if field == "state":
        arm["records"][0]["state"] = "00" * 32
    if field == "score":
        arm["records"][-1]["native"][0] = float("nan")
    with pytest.raises(AssertionError):
        report.check_arm(arm, ref)


def test_archive(tmp_path):
    for t in report.audit.POOLS:
        (tmp_path / str(t)).symlink_to(
            (report.ROOT / str(t)).resolve(), target_is_directory=True
        )
    rows = report.report(tmp_path)
    assert len(rows) == 8
    for r in rows:
        assert r["gap_change"] == pytest.approx(r["nv_change"] - r["mx_change"])
        assert r["gap_change"] == pytest.approx(r["loose_delta_loss"] - r["delta_loss"])
    for filename in ("summary.csv", "scores.csv", "norms.csv"):
        assert (tmp_path / filename).read_bytes() == (
            report.ROOT / filename
        ).read_bytes()


def test_family_exclusion_is_same_gradient_only():
    src = report.ROOT / "4096" / "731.json"
    control = report.load(report.ROOT.parent / "4096" / "731.json")
    rows = list(report.diagnostics(4096, 731, report.load(src), control))
    assert len(rows) == 8
    for r in rows:
        for g in task.FAMILIES:
            assert 0 <= r["above_one_without_" + g] <= r["loose_above_one"]
        if r["loose_above_one"]:
            assert sum(r[g + "_share"] for g in task.FAMILIES) == pytest.approx(1)
