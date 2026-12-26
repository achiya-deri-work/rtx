"""Independently check archived H128 measurements and order projections."""

import json

import pytest

from benchmarks.report_situ_h128_front import (
    ROOT,
    audit,
    phases,
    save,
    select,
    tables,
    trajectories,
)


def test_front_archive(tmp_path):
    results = tables()
    results.update({"tuned_" + k: v for k, v in tables(tuned=True).items()})
    results["phases"] = phases()
    for name, rows in results.items():
        assert len(rows) == (18 if name == "phases" else 8)
    runs = trajectories()
    # Both formats and both evaluation modes share one row per budget.
    assert len(runs["validation"]) == 2 * (30 + 5) and len(runs["late"]) == 8
    for row in runs["validation"]:
        for mode in ("native", "bf16"):
            for arm in ("mx", "nv"):
                assert row[f"{mode}_loss_{arm}"] > 0
                assert 0 <= row[f"{mode}_accuracy_{arm}"] <= 100
    assert len(runs["runtime"]) == 4
    results.update(runs)
    save(tmp_path, results)
    for name in results:
        assert (ROOT / f"{name}.csv").read_bytes() == (
            tmp_path / f"{name}.csv"
        ).read_bytes()


@pytest.mark.parametrize("field", ["orders", "init", "history", "checks", "timing"])
def test_reject_changes(field):
    d = json.loads((ROOT / "hfront64tuned.json").read_text())
    prior = json.loads((ROOT / "hfront64both.json").read_text())
    ref = json.loads((ROOT.parent / "muon/hmuon64mx.json").read_text())
    r = d["arms"]["publish_new"]
    if field == "orders":
        d["orders"][1][0] = "publish_new"
    elif field == "init":
        d["init"] = "bad"
    elif field == "timing":
        r["ms"][0][0] = float("inf")
    else:
        r[field][-1][-1] += 0.02
    with pytest.raises(AssertionError):
        audit(d, ref, prior)


def test_exact_front_archive(tmp_path):
    results = tables(exact=True)
    assert len(results["costs"]) == 12 and len(results["ratios"]) == 18
    save(tmp_path, results)
    for name in results:
        assert (ROOT / "exact" / f"{name}.csv").read_bytes() == (
            tmp_path / f"{name}.csv"
        ).read_bytes()
    d = json.loads((ROOT / "exact/hexact128f32.json").read_text())
    ref = json.loads((ROOT.parent / "muon/hmuon128mx.json").read_text())
    d["arms"]["mx_ordered"]["history"][128][2] += 0.01
    with pytest.raises(AssertionError):
        audit(d, ref)


def test_exact_screen():
    record = json.loads((ROOT / "hopt128.json").read_text())
    rows = record["qkvnv"]
    for r in rows:
        r["ms"] = [1.0] * 10
    rows[1]["ms"] = [0.989] * 10
    rows[2]["ms"] = [0.45] * 10
    rows[2]["err"][1] = 1e-5
    assert select(record)["qkvnv"] == rows[0]["p"]
    rows[1]["ms"] = [0.98] * 10
    assert select(record)["qkvnv"] == rows[1]["p"]
