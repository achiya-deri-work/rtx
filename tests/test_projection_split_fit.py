"""D512 schedule screens, timing groups and queue controls."""

import json

import pytest

from benchmarks.report_projection_split_fit import ROOT, queue, rebuild
from benchmarks.report_projection_turns import screen_rows


def test_tables(tmp_path):
    rebuild(ROOT, tmp_path)
    for name in ("screens.csv", "paired.csv", "queue.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.parametrize(
    "change", ["order", "rng", "truncated", "pending", "warm", "growth", "environment"]
)
def test_queue_rejects_bad_controls(change):
    d = json.loads((ROOT / "queue01.json").read_bytes())
    if change == "order":
        d["reverse"] = False
    elif change == "rng":
        d["rows"][1]["rng"] = "altered"
    elif change == "truncated":
        d["rows"].pop()
    elif change == "pending":
        next(r for r in d["rows"] if r["mode"] == "queue")["pending"] = False
    elif change == "warm":
        next(r for r in d["rows"] if r["mode"] == "fresh")["us"].pop()
    elif change == "growth":
        d["growth"] = 4096
    else:
        d["connections"] = "1"
    with pytest.raises(AssertionError):
        list(queue(d, 1, 0))


@pytest.mark.parametrize("label", ["half", "split", "wide"])
def test_reject_different_plan(label):
    pair = json.loads((ROOT / f"{label}pair0.json").read_bytes())
    pair["choice"]["1"] = [-1]
    with pytest.raises(AssertionError):
        list(screen_rows(ROOT / f"{label}0.json", pair, label, 0))
