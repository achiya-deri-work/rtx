"""Recompute full-update ratios from both D512 capture orders."""

import json

import pytest

from benchmarks.report_dense_rotary import ROOT, report, timing


def test_rotary_archive(tmp_path):
    report(ROOT, tmp_path)
    assert (tmp_path / "updates.csv").read_bytes() == (ROOT / "updates.csv").read_bytes()


@pytest.mark.parametrize("damage", ("history", "validation", "order"))
def test_reject_unmatched_control(tmp_path, damage):
    name = "densefuse0.json"
    doc = json.loads((ROOT / name).read_bytes())
    if damage == "history":
        doc["history"]["tile1"][-1][0] += 0.01
    elif damage == "validation":
        doc["checks"][-1]["scores"]["mx"][0] += 0.01
    else:
        rows = doc["rows"]
        rows[0], rows[1] = rows[1], rows[0]
    (tmp_path / name).write_text(json.dumps(doc))
    with pytest.raises(AssertionError):
        list(timing(tmp_path, 0, "densefuse"))
