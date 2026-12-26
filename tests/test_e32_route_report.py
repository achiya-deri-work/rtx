"""Keep the matched E32 scorecard from comparing mismatched assignments."""

import json
from pathlib import Path

import pytest

from benchmarks.report_bidi_targets import measure
from benchmarks.report_e32_route_overlap import verify

ROOT = Path("docs/nvfp4_goal/masked_e32/stack/concurrent")


@pytest.mark.parametrize("stem", ["ecombine", "erepeat"])
@pytest.mark.parametrize("board,optimizer", enumerate(("adamw", "muon")))
def test_matched_schedule(stem, board, optimizer):
    path = ROOT / f"{stem}{board}.json"
    row = measure(path, "E32", optimizer, "nv_side_count", 8192, base="mx_side_count")
    assert row["steps"] == 524
    with pytest.raises(AssertionError):
        measure(path, "E32", optimizer, "nv_side_count", 8192, base="mx")


@pytest.mark.parametrize("board,optimizer", enumerate(("adamw", "muon")))
@pytest.mark.parametrize("variant", ("cast", "direct"))
def test_gradient_reuse(board, optimizer, variant):
    path = ROOT.parent / "gradient_reuse" / f"e{variant}{board}.json"
    arm = f"nv_side_{variant}_count"
    row = measure(path, "E32", optimizer, arm, 8192, base="mx_side_count")
    assert row["steps"] == 524 and row["target"] == 1.25
    doc = json.loads(path.read_bytes())
    ratios = doc["pairs"][f"mx_side_count_to_{arm}"]["groups"]
    assert row["passes"] == sum(r >= 1.25 for r in ratios)
    with pytest.raises(AssertionError):
        measure(path, "E32", optimizer, arm, 8192, base="mx")


@pytest.mark.parametrize("error", ["tile", "reading", "validation", "plan"])
def test_reject_drift(error):
    doc = json.loads((ROOT / "ecombine0.json").read_bytes())
    if error == "tile":
        doc["count_tile"] = [128, 4]
    elif error == "reading":
        doc["history"]["nv_side_count"][310][2] += 1e-6
    elif error == "validation":
        doc["checks"][-1]["scores"]["mx_side_count"][1] += 1e-6
    else:
        doc["plans"]["nv_side_count"]["shared"]["gu_parallel"] = ""
    with pytest.raises(AssertionError):
        verify(ROOT, 0, doc)


@pytest.mark.parametrize("board,optimizer", enumerate(("adamw", "muon")))
@pytest.mark.parametrize("tile", ("v4", "norm2"))
def test_matched_residual(board, optimizer, tile):
    path = ROOT.parent / "residual" / f"ematch{board}.json"
    arm = f"nv_side_{tile}_count"
    base = f"mx_side_{tile}_count"
    row = measure(path, "E32", optimizer, arm, 8192, base=base)
    doc = json.loads(path.read_bytes())
    assert row["speed"] == doc["pairs"][base + "_to_" + arm]["speed"]
    for other in (
        "mx_side_count",
        "mx_side_norm2_count" if tile == "v4" else "mx_side_v4_count",
    ):
        with pytest.raises(AssertionError):
            measure(path, "E32", optimizer, arm, 8192, base=other)
