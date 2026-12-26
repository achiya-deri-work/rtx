"""Audit fresh training measurements and keep supplied operands separate."""

import json
import math
from pathlib import Path
from statistics import median

import pytest

from benchmarks.compare_situ_backward import ORDERS
from benchmarks.compare_situ_mx import speed
from benchmarks.tune_eden_projection import MXFP8Problem, plan
from rtx.configs.projection_pipeline import Pipeline

ROOT = Path("docs/nvfp4_goal/projection_direct/transfer/pipeline/supply")


@pytest.mark.parametrize("board", [0, 1])
def test_paired(board):
    d = json.loads((ROOT / f"supplya{board}.json").read_bytes())
    assert d["seeds"] == [711, 712, 713, 714]
    assert d["reverse"] == bool(board)
    assert d["orders"] == list(ORDERS) and d["gap"] == 4 and d["replays"] == 12
    _, expected = plan("mx", 1, MXFP8Problem(4096, 512, 512))
    assert d["mx"] == json.loads(json.dumps(expected))
    assert d["nv"] == {
        "fwd": Pipeline(stages=2, unroll=3, stripe=2 - board).key,
        "dx": "coop_3",
        "dw": "64x64",
        "parallel": "dw_first",
        "prepack": False,
    }
    assert set(d["pairs"]) == {"fresh", "x", "w", "xw"}
    assert set(d["scores"]) == set(d["pairs"]) | {"mx"}
    for k, s in d["scores"].items():
        assert len(s) == 3 and all(c > 0.99 and 0 <= err < 0.14 for c, err in s)
        if k != "mx":
            assert s[0] == d["scores"]["fresh"][0]
    for row in d["pairs"].values():
        groups = row["groups"]
        ratios, summary = speed(groups)
        assert ratios == row["ratios"] and summary == row["speed"]
        for group, order, budget in zip(groups, ORDERS, row["budget_us"], strict=True):
            assert [r[0] for r in group] == [
                "mx" if (l == "A") ^ bool(board) else "nv" for l in order
            ]
            assert all(
                math.isclose(f + b, j, abs_tol=0.001) and min(f, b) > 0
                for _, f, b, j in group
            )
            limit = median(r[1] for r in group if r[0] == "mx") / 1.35
            assert budget == limit - median(r[1] for r in group if r[0] == "nv")
        for key in ("mx", "nv"):
            assert row["us"][key] == [
                median(r[i] for g in groups for r in g if r[0] == key)
                for i in (1, 2, 3)
            ]


def test_screen_trials():
    files = sorted(p for p in ROOT.glob("*.json") if not p.name.startswith("supply"))
    assert len(files) == 11
    for p in files:
        d = json.loads(p.read_bytes())
        board = p.stem[-1]
        assert (
            d["device"]
            == json.loads((ROOT / f"supplya{board}.json").read_bytes())["device"]
        )
        assert d["copies"] == 8
        times = d["us"]
        assert all(
            len(ts) == 24 and all(math.isfinite(t) and t > 0 for t in ts)
            for ts in times.values()
        )
        assert set(list(times)[:2]) == {f"4_2_2_64_64_2_{s}_1" for s in (1, 2)}
