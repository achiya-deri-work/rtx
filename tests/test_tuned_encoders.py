"""Replay the tuned-stack scorecard without a GPU or the training corpus."""

import csv

import pytest

from benchmarks import report_tuned_encoders as report


def test_tuned_encoders_rebuild(tmp_path):
    summary = report.report(out=tmp_path)
    assert len(summary) == 6
    html = (tmp_path / "index.html").read_text()
    assert html.count("<details>") == 6
    assert html == (report.ROOT / "index.html").read_text()
    for name, count in (("seeds", 18), ("updates", 36), ("summary", 6)):
        path = tmp_path / f"{name}.csv"
        assert path.read_bytes() == (report.ROOT / path.name).read_bytes()
        with path.open() as f:
            assert len(list(csv.DictReader(f))) == count


@pytest.mark.parametrize(
    "error",
    [
        "state",
        "rng",
        "frozen",
        "count",
        "time",
        "start",
        "cursor",
        "gradient",
        "history",
        "width",
        "tuning",
        "retained",
        "group",
        "screen",
        "board",
        "torch",
        "source",
    ],
)
def test_reject_corrupt_dense_result(error):
    opt = "muon"
    seed = 741 if error in ("state", "rng") else 743
    data = report.read(report.ROOT / "d1024" / f"{opt}{seed}.json")
    anchor = report.original(1024, opt)
    t = data["continuation"]
    if error in ("state", "rng"):
        data["start_state"][error]["digest"] = "ab" * 32
    elif error == "frozen":
        t["final_state"]["rng"] = data["start_state"]["rng"]
    elif error == "count":
        t["rows"][0]["count"] -= 1
    elif error == "time":
        t["rows"][-1]["wall_ms"] += 0.1
    elif error == "start":
        t["start"] = t["end"]
    elif error == "cursor":
        t["final_state"]["cursor"] -= 1
    elif error == "gradient":
        t["history"][0][2] = float("inf")
    elif error == "history":
        data["pair"]["history"]["B"][1000][2] += 1
    elif error == "width":
        data["pair"]["recipe"]["width"] = 512
    elif error == "tuning":
        data["tuning"][0]["trials"] = 1
    elif error == "retained":
        del data["tuning"][0]["phases"]
    elif error == "group":
        data["pair"]["rows"][0]["group"] = 1
    elif error == "screen":
        data["pair"]["screen"] = "ff" * 32
    elif error == "board":
        data["pair"]["device"] = "wrong"
    elif error == "torch":
        data["pair"]["torch"] = "wrong"
    elif error == "source":
        data["reference"] = "dd" * 32
    with pytest.raises(AssertionError):
        report.verify_dense(data, 1024, opt, seed, anchor)


def test_no_partial_clock_mean(tmp_path):
    report.report(out=tmp_path)
    with (tmp_path / "seeds.csv").open() as f:
        data = list(csv.DictReader(f))[:3]
    records = [
        {
            k: float(v)
            for k, v in r.items()
            if k not in ("model", "optimizer", "within_budget")
        }
        for r in data
    ]
    for i, row in enumerate(records):
        row.update(model="D512", optimizer="adamw")
        row["within_budget"] = i > 0
    summary = report.aggregate("D512", "adamw", records)
    assert summary["clock_matches"] == 2
    assert summary["equal_clock_nv_delta_loss"] is None
    assert summary["equal_data_nv_delta_loss"] is not None
