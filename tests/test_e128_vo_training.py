"""Audit the 2 x 2 E128 weight-gradient training matrix."""

import json

import pytest

from benchmarks import report_e128_vo_training as report


def test_conditional_effects():
    loss = {"nv": 8, "o_dw": 6, "v_dw": 9, "ov_dw": 5}
    assert report.effects(loss) == {
        "o_only": -2,
        "v_only": 1,
        "both": -3,
        "o_given_v": -4,
        "v_given_o": -1,
        "interaction": -2,
        "o_average": -3,
        "v_average": 0,
    }


@pytest.mark.parametrize(
    "fault", ["switch", "warmup", "rng", "repair", "mask", "loss", "optimizer"]
)
def test_bad_run_rejected(fault):
    doc = json.loads((report.ROOT / "adamw741_o_dw.json").read_bytes())
    args = report.control("adamw", 741)
    report.verify(doc, "o_dw", *args)
    if fault == "switch":
        doc["flags"][0] = True
    elif fault == "warmup":
        doc["history"][0][0] += 1
    elif fault == "rng":
        doc["rng"] = "0" * 64
    elif fault == "repair":
        doc["repairs"] = [[32, 1]]
    elif fault == "mask":
        doc["extra"]["seed"] += 1
    elif fault == "loss":
        doc["final"]["common"][0] = float("nan")
    else:
        doc["meta"]["opt"] = "muon"
    with pytest.raises(AssertionError):
        report.verify(doc, "o_dw", *args)


def test_archive_rebuild(tmp_path):
    report.summarize(out=tmp_path)
    assert (report.ROOT / "index.html").read_bytes() == (
        tmp_path / "index.html"
    ).read_bytes()
    for name in ("summary", "scores", "effects"):
        filename = name + ".csv"
        assert (report.ROOT / filename).read_bytes() == (
            tmp_path / filename
        ).read_bytes()
