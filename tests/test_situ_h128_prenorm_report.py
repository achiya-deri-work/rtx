"""Check the screened head, shared data and matching precision plans."""

import pytest

from benchmarks.report_situ_h128_prenorm import (
    BASE,
    ROOT,
    load,
    report,
    save,
    screen,
    validate,
)


def test_archive(tmp_path):
    data = report()
    assert len(data["times"]) == 20 and len(data["ratios"]) == 10
    assert len(data["head_screen"]) == 26
    assert len(data["gradient"]) == 6
    save(tmp_path, data)
    for name in data:
        assert (tmp_path / f"{name}.csv").read_bytes() == (
            ROOT / f"{name}.csv"
        ).read_bytes()


@pytest.mark.parametrize(
    "field",
    [
        "align_head",
        "prenorm",
        "init",
        "data",
        "selected",
        "timings",
        "error",
        "missing",
    ],
)
def test_reject(field):
    run = load(ROOT / "hpr128early.json")
    ref = load(BASE / "hpool128x32panel.json")
    table = load(ROOT / "head768.json")
    if field == "timings":
        run["groups"][0]["publish"][1] = float("nan")
    elif field == "error":
        table["rows"][2]["rel"][1] = 0.5
    elif field == "missing":
        table["rows"].pop()
    else:
        run[field] = None
    with pytest.raises(AssertionError):
        validate(run, ref, "early")
        screen(table, ref)
