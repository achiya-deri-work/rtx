"""Check the E32 factorial, complete training steps and comparison order."""

import json
from pathlib import Path

import pytest

from benchmarks.report_situ_axis_fit import save, screen, steps, timings

ROOT = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/axis_fit"


@pytest.mark.parametrize("make", (screen, steps, timings))
def test_rebuild(tmp_path, make):
    csv = make.__name__ + ".csv"
    save(tmp_path / csv, make(ROOT))
    assert (tmp_path / csv).read_bytes() == (ROOT / csv).read_bytes()


@pytest.mark.parametrize("name", ["axstep0grouped", "axfit0", "axtail0_0"])
def test_incomplete(tmp_path, name):
    path = name + ".json"
    d = json.loads((ROOT / path).read_text())
    if name.startswith("axstep"):
        d["samples"].pop()
        make = steps
        for f in ROOT.glob("axstep*.json"):
            (tmp_path / f.name).write_bytes(f.read_bytes())
    elif name.startswith("axfit"):
        d["draws"].pop()
        make = screen
    else:
        d["pairs"]["mx"]["groups"][1][1][0] = "nv"
        make = timings
    (tmp_path / path).write_text(json.dumps(d))
    with pytest.raises(ValueError):
        make(tmp_path)
