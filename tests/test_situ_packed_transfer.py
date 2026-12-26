"""Ensure both control pairs retain the requested order and shared updates."""

import pytest

from benchmarks import report_situ_adam_finish as finish
from benchmarks import report_situ_packed_transfer as report
from benchmarks.compare_situ_packed_transfer import CASES, plans, sequence


@pytest.mark.parametrize("idx", CASES)
def test_transfer_plans(idx):
    p = plans(idx)
    s = p["nv"]
    assert s.dx_panel == 0 and s.joint_scatter and s.scatter_dy
    assert s.plan(rotation_size=16, square_weights=True).row_restore


@pytest.mark.parametrize("reverse", [False, True])
def test_order(reverse):
    doc = {"groups": []}
    for group, s in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        if reverse:
            s = s.translate(str.maketrans("AB", "BA"))
        group_rows = []
        for slot, key in enumerate(sequence(group, s, reverse)):
            actual = {"fresh": "dynamic", "delayed": "staged", "mx": "mx"}[key]
            group_rows.append({"key": actual, "ms": [slot]})
        doc["groups"].append(group_rows)
    samples = report.observations(doc, reverse)
    for a, b in zip(samples["mx"], samples["dynamic"], strict=True):
        assert len(a["mx"]) == len(a["staged"]) == len(b["dynamic"]) == 4
        assert a["staged"] == b["staged"]
    doc["groups"][0][0]["key"] = "unknown"
    with pytest.raises(AssertionError):
        report.observations(doc, reverse)


def test_complete_transfer_report(tmp_path):
    root = report.task.ROOT
    for idx in CASES:
        for device in range(2):
            name = f"case{idx}gpu{device}.json"
            (tmp_path / name).write_bytes((root / name).read_bytes())
    report.report(tmp_path)
    assert (root / "timing.csv").read_bytes() == (tmp_path / "timing.csv").read_bytes()


def test_finish_report(tmp_path):
    root = finish.task.ROOT
    for path in root.glob("case*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    finish.report(tmp_path)
    assert (root / "timing.csv").read_bytes() == (tmp_path / "timing.csv").read_bytes()
