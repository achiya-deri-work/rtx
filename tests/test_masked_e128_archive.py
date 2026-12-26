"""Audit the paired E128 timing and learning records without launching training."""

import json

import pytest

from benchmarks.plot_masked_e128 import render
from benchmarks.report_masked_e128 import ROOT, measure, verify


def test_reports_reproduce(tmp_path):
    for p in ROOT.glob("*.json"):
        (tmp_path / p.name).symlink_to(p.resolve())
    render(tmp_path)
    for name in ("curves.csv", "updates.csv", "seeds.csv", "summary.csv", "index.html"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.parametrize(
    "field",
    (
        "router",
        "precision",
        "nonfinite",
        "stale",
        "clock",
        "repair",
        "ratio",
        "controls",
    ),
)
def test_reject_invalid(field):
    d = json.loads((ROOT / "adamw741.json").read_text())
    if field == "router":
        d["recipe"]["sinkhorn"] = 32768
    elif field == "precision":
        d["recipe"]["A"] = "mixed"
    elif field == "nonfinite":
        d["history"]["A"][432][0] = float("nan")
    elif field == "stale":
        d["rows"][-1]["step"] -= 1
    elif field == "clock":
        d["rows"][2]["wall_ms"] = -0.1
    elif field == "repair":
        d["repairs"].append([80, 1])
    elif field == "ratio":
        d["ratios"]["wall_ms"][3] *= 1.01
    else:
        d["counts"]["qkv"] = 0
    with pytest.raises(AssertionError):
        verify(d, "adamw", 741)
        measure(d)
