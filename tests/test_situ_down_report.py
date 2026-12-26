"""Require matched schedules and all recorded paired samples in the E32 report."""

import json
from pathlib import Path

import pytest

from benchmarks.report_situ_down_save import timings


@pytest.mark.parametrize(
    "case", ["missing", "reordered", "wrong_plan", "bad_ratio", "clean"]
)
def test_paired_results(tmp_path, case):
    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/down_save"
    for gpu in range(2):
        file = f"dspair{gpu}.json"
        rows = json.loads((root / file).read_text())
        if gpu:
            timing = rows[0]["pairs"]["mixed_stream"]
            if case == "missing":
                timing["groups"].pop()
            elif case == "reordered":
                timing["groups"][0].reverse()
            elif case == "wrong_plan":
                rows[1]["base"]["gate"] = "unknown"
            elif case == "bad_ratio":
                timing["speedup"][2] += 0.03
        (tmp_path / file).write_text(json.dumps(rows))
    if case == "clean":
        timings(tmp_path)
        assert (tmp_path / "timings.csv").read_bytes() == (
            root / "timings.csv"
        ).read_bytes()
    else:
        with pytest.raises(ValueError):
            timings(tmp_path)
