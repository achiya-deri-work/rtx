"""Audit the 4K D512 single-call and throughput measurements offline."""

import json

import pytest

from benchmarks.report_projection_panels import ROOT, TURNS, cadence, rebuild
from benchmarks.report_projection_turns import rebuild as previous


def test_panel_records(tmp_path):
    rebuild(ROOT, tmp_path)
    for name in ("screens", "paired", "cadence", "spans"):
        assert (tmp_path / f"{name}.csv").read_bytes() == (
            ROOT / f"{name}.csv"
        ).read_bytes()


def test_prior_schedules(tmp_path):
    previous(TURNS, tmp_path)
    for name in ("screens", "paired"):
        assert (tmp_path / f"{name}.csv").read_bytes() == (
            TURNS / f"{name}.csv"
        ).read_bytes()


@pytest.mark.parametrize("field", ["rows", "trace", "count", "reverse"])
def test_fail_closed(field):
    doc = json.loads((ROOT / "cadence0.json").read_bytes())
    if field == "rows":
        del doc["rows"][3]
    elif field == "count":
        doc["count"] = 16
    else:
        doc[field] = True
    with pytest.raises(AssertionError):
        list(cadence(doc, 0))
