"""Audit both weight-writer timing reports from their original observations."""

import json
from pathlib import Path

import pytest

from benchmarks import report_situ_adam_pack as scores

ROOT = Path("docs/nvfp4_goal/directional/writeback")


@pytest.mark.parametrize("opt", ["adamw", "muon"])
def test_score(opt, tmp_path):
    src = ROOT / "muon" if opt == "muon" else ROOT
    for i in (0, 1):
        f = src / f"pair{i}.json"
        (tmp_path / f.name).write_bytes(f.read_bytes())
        data = json.loads(f.read_text())
        assert data["optimizer"] == opt
        assert len(list(scores.rows(data, i))) == 20
        data["pairs"]["mx"][0]["mx"][0][3] += 1
        with pytest.raises(AssertionError):
            list(scores.rows(data, i))
    scores.report(tmp_path)
    assert (tmp_path / "timing.csv").read_bytes() == (src / "timing.csv").read_bytes()
