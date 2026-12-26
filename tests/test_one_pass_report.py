"""The reported ratios require both boards, the prescribed order and raw data."""

import json
from pathlib import Path

import pytest

from benchmarks.report_situ_one_pass import timings


@pytest.mark.parametrize(
    "change", ["timing", "order", "gain", "schedule", "coverage", None]
)
def test_reject_unmatched_timing(tmp_path, change):
    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/one_pass"
    for gpu in (0, 1):
        file = f"oneconfirm{gpu}.json"
        rows = json.loads((root / file).read_text())
        if gpu == 1:
            arm = rows[0]["pairs"]["mx"]
            if change == "timing":
                arm["groups"][1][0][1] = 0
            elif change == "order":
                arm["groups"][2].reverse()
                arm["groups"][2][0][0] = "mx"
            elif change == "gain":
                arm["speedup"][0] += 0.1
            elif change == "schedule":
                rows[0]["nv"]["down_panel"] = 0
            elif change == "coverage":
                rows.pop()
        (tmp_path / file).write_text(json.dumps(rows))
    if change is None:
        timings(tmp_path)
        assert (tmp_path / "timings.csv").read_text() == (
            root / "timings.csv"
        ).read_text()
    else:
        with pytest.raises(ValueError):
            timings(tmp_path)
