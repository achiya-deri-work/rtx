"""Validate paired controls and catch missing or altered timing samples."""

import json

import pytest

from benchmarks.report_situ_published_grid import ROOT, verify


def test_publication_records():
    record = json.loads((ROOT / "reg1280.json").read_text())
    rows = list(verify(record, 128, 0, False))
    assert len(rows) == 10
    assert rows[5]["groups_passing"] == 0 and rows[6]["groups_passing"] == 4
    with pytest.raises(ValueError, match="candidate"):
        list(verify(record, 128, 0, True))
    record["nv_pair"]["groups"][0]["nv"].pop()
    with pytest.raises(ValueError, match="sample counts"):
        list(verify(record, 128, 0, False))


def test_published_timing_guard():
    record = json.loads((ROOT / "reg641.json").read_text())
    record["mx_pair"]["groups"][0]["publish"][0][0] += 0.01
    with pytest.raises(ValueError, match="phase timings"):
        list(verify(record, 64, 1, False))


def test_archive_cannot_enable_unmeasured_panel():
    record = json.loads((ROOT / "reg1280.json").read_text())
    record["nv"]["half_panel"] = True
    record["variants"]["registered"]["half_panel"] = True
    with pytest.raises(ValueError, match="candidate"):
        list(verify(record, 128, 0, False))
