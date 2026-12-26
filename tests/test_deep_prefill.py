"""Offline qualification of eight-block E128 inference and timing controls."""

import pytest

from benchmarks import report_deep_prefill as report


def test_regenerate(tmp_path):
    for path in report.DEST.glob("*.json"):
        (tmp_path / path.name).symlink_to(path.resolve())
    rows, costs = report.report(tmp_path)
    assert len(rows) == 16 and len(costs) == 6
    for name in ("paired.csv", "setup.csv", "trials.csv", "stages.csv"):
        assert (tmp_path / name).read_bytes() == (report.DEST / name).read_bytes()


@pytest.mark.parametrize(
    "error",
    [
        "same_pid",
        "weights",
        "policy",
        "plan",
        "setup",
        "logits",
        "reuse",
        "omitted",
        "input",
        "quota",
        "count",
        "order",
        "pair",
        "time",
        "score",
    ],
)
def test_modified(error):
    raw = (report.DEST / "setup0.json").read_bytes()
    doc = report.read(report.DEST / "timing0.json")
    cap = doc["captures"]["8192"]
    score = cap["scores"]["nv"]
    if error == "same_pid":
        doc["pid"] = report.read(report.DEST / "setup0.json")["pid"]
    elif error == "weights":
        doc["meta"]["weights"] = "0" * 64
    elif error == "policy":
        doc["policy"]["max_trials"] = 2
    elif error == "plan":
        doc["modes"]["mx"]["plans"].pop()
    elif error == "setup":
        doc["modes"]["nv"]["calls"]["512"]["first_s"] = 0
    elif error == "logits":
        doc["modes"]["nv"]["calls"]["512"]["hash"] = "0" * 64
    elif error == "reuse":
        doc["observations"].clear()
    elif error == "omitted":
        doc["timings"].pop()
    elif error == "input":
        cap["inputs"][0] = cap["inputs"][1]
    elif error == "quota":
        doc["meta"]["recipe"]["pools"] = 1
    elif error == "count":
        score["targets"] -= 1
    elif error == "order":
        d = doc["timings"][0]["samples"]
        d[0], d[1] = d[1], d[0]
    elif error == "pair":
        doc["timings"][0]["nv_speedup"] += 0.1
    elif error == "time":
        doc["timings"][0]["samples"][1]["us"] = float("nan")
    elif error == "score":
        score["accuracy"] = 1.1
    with pytest.raises(AssertionError):
        report.check(0, raw, doc)


@pytest.mark.parametrize(
    "field", ["counts", "replay", "journal", "plans", "logits", "source", "workers"]
)
def test_setup_evidence(field):
    def load(tag):
        return report.read(report.DEST / f"{tag}1.json")

    d = load("timing")
    isolated = load("stages")
    a, b = load("private"), load("shared")
    if field == "counts":
        isolated["rows"][0]["builds"] = 0
    elif field == "replay":
        isolated["rows"][2]["digest"] = "0" * 64
    elif field == "journal":
        a["observations"].clear()
    elif field == "plans":
        b["modes"]["nv"]["plans"].pop()
    elif field == "logits":
        b["modes"]["mx"]["calls"]["512"]["hash"] = "0" * 64
    elif field == "source":
        b["source"] = "0" * 64
    elif field == "workers":
        b["pid"] = a["pid"]
    with pytest.raises(AssertionError):
        list(report.check_stages(1, d, isolated, a, b))
