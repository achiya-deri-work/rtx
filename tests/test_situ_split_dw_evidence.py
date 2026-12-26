"""Audit held-out dW evidence and reject stale or crossed trials."""

import json

import pytest

from benchmarks.report_situ_split_dw import ROOT, layers, model


@pytest.mark.parametrize("board", (0, 1))
def test_schedule_and_histories(board):
    def load(name):
        return json.loads((ROOT / f"{name}{board}.json").read_text())

    screen, results = load("splitrun"), load("splitwhole")
    assert all(r["min_vs_base_backward"] > 1 for r in layers(screen, results, board))
    results["rows"][0]["plan"]["gu_dw_tile"] = "64x64"
    with pytest.raises(AssertionError):
        list(layers(screen, results, board))

    d = load("skstack32768_")
    model(d, board)
    d["history"]["nv_fast"][0][0] += 1
    with pytest.raises(AssertionError):
        model(d, board)
