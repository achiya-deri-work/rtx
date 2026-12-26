"""Reject partial E32 comparisons and keep zero-row probes separate."""

import csv
import json
from pathlib import Path

import pytest

from benchmarks.report_situ_axis_tiles import SCHEDULES, report


@pytest.mark.parametrize(
    "change", ["partial", "wrong_seed", "schedule", "order", "wrong_result", None]
)
def test_pair_audit(tmp_path, change):
    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/axis_tiles"
    for key in SCHEDULES:
        for board in (0, 1):
            name = f"{key}{board}.json"
            records = json.loads((root / name).read_text())
            if name == "normal01.json":
                pair = records[1]["pairs"]["mx"]
                if change == "partial":
                    records.pop()
                if change == "wrong_seed":
                    records[1]["timing_seed"] = 876
                if change == "schedule":
                    records[1]["confirm"] = "x64+pairsx+rng"
                if change == "order":
                    pair["groups"][0][0][0] = "nv"
                if change == "wrong_result":
                    pair["speedup"][0] *= 2
            (tmp_path / name).write_text(json.dumps(records))
    if change:
        with pytest.raises(ValueError):
            report(tmp_path)
    else:
        report(tmp_path)
        for file in ("timings.csv", "coverage.csv"):
            assert (root / file).read_bytes() == (tmp_path / file).read_bytes()
        with (tmp_path / "coverage.csv").open() as f:
            winners = [
                (r["draw"], r["tokens"], r["schedule"])
                for r in csv.DictReader(f)
                if r["pass_both"] == "True"
            ]
        assert winners == [
            ("ordinary", "8192", "x64+pairss+rng"),
            ("ordinary", "8192", "corrected"),
            ("zeros", "8192", "corrected"),
        ]
