"""Check the measured graph attributes, per-axis comparisons and fresh pairs."""

import json

import pytest

from benchmarks.report_projection_launch import ROOT, check_nodes, rebuild


def test_rebuild(tmp_path):
    rebuild(ROOT, tmp_path)
    for field in ("screens", "ablation", "paired"):
        assert (tmp_path / f"{field}.csv").read_bytes() == (
            ROOT / f"{field}.csv"
        ).read_bytes()


@pytest.mark.parametrize(
    "bad", ["pack", "gemm", "cluster", "wait", "serial", "resources"]
)
def test_reject_unapplied_setting(bad):
    doc = json.loads((ROOT / "attrs0.json").read_bytes())
    pair = json.loads((ROOT / "pair0.json").read_bytes())
    row = doc["rows"]["0_1_100_100"]
    if bad in {"pack", "gemm"}:
        row[bad]["carveout"] = -1
    elif bad == "cluster":
        row["gemm"]["cluster"] = [1, 1, 1]
    elif bad == "wait":
        row["edge"] = [0, 0, 0]
    elif bad == "serial":
        doc["rows"]["1_0_-1_-1"]["edge"] = [1, 1, 0]
    else:
        row["gemm"]["block"] = 256
    with pytest.raises(AssertionError):
        check_nodes(doc, pair)
