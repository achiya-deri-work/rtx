"""Subset attribution, frozen protocol and archived result checks."""

import copy
import json

import pytest

from benchmarks import report_output_block_transfer as transfer
from benchmarks import report_output_blocks as report


def test_attribution():
    # Block 1 adds 0.75. Blocks 2 and 3 have a pure joint cost of 0.5.
    v = {m: 0.75 * (m & 1) - 0.5 * ((m & 6) == 6) for m in report.MASKS}
    assert report.attribution(v) == pytest.approx([0.75, -0.25, -0.25, 0, 0, 0])
    assert report.label(17) == "1+5"
    assert report.label(0) == "none"


@pytest.mark.parametrize(
    ("one", "pair", "chosen"), [(0.9, 1, 2), (0.89, 1, 6), (-1, -2, 0), (2, 1, 2)]
)
def test_frozen_rule(one, pair, chosen):
    values = {m: -5 for m in report.MASKS}
    values.update({0: 0, 2: one, 6: pair, 63: 9})
    assert report.select(values) == chosen


def test_screen_artifacts(tmp_path):
    report.report(out=tmp_path)
    files = list(tmp_path.glob("*.csv"))
    assert len(files) == 5
    for f in files:
        assert f.read_bytes() == (report.ROOT / f.name).read_bytes()


@pytest.mark.parametrize("field", ["full", "none", "duplicate", "rng", "mask"])
def test_reject_bad_screen(field):
    d = json.loads((report.ROOT / "adamw751.json").read_bytes())
    result = d["results"]
    if field == "mask":
        del result["2"]
    elif field == "rng":
        result["18"]["rng"] = "x"
    elif field == "duplicate":
        result["7"] = copy.deepcopy(result["3"])
    else:
        result["63" if field == "full" else "0"]["scores"][0][0] += 1e-3
    with pytest.raises(AssertionError):
        report.validate(d, "adamw", 751)


def test_confirmation_artifacts(tmp_path):
    transfer.report(out=tmp_path)
    page = (tmp_path / "index.html").read_text()
    assert page == (report.ROOT / "index.html").read_text() and "__DATA__" not in page
    view = json.loads(page.split("const DATA=", 1)[1].split(";\n", 1)[0])
    assert set(view["chosen"]) == {"adamw", "muon"} and len(view["final"]) == 8
    for opt, loss in view["loss"].items():
        assert len(loss) == 3
        docs, _ = report.load(report.ROOT, opt)
        for doc, scores in zip(docs, loss, strict=True):
            assert len(scores) == 64
            for i, values in enumerate(scores):
                assert values == [v[0] for v in doc["results"][str(i)]["scores"]]
    files = list(tmp_path.glob("*.csv"))
    assert len(files) == 5
    for f in files:
        assert f.read_bytes() == (report.ROOT / f.name).read_bytes()


@pytest.mark.parametrize(
    "field", ["choice", "handoff", "rng", "timing", "replay", "mask_seed", "holdout"]
)
def test_reject_bad_confirmation(field):
    docs, hashes = report.load(report.ROOT, "muon")
    base, *_ = report.parent.load_screen(report.parent.ROOT, "muon", 751)
    d = json.loads((report.ROOT / "confirm/muon911.json").read_bytes())
    mask = report.select(report.aggregate(docs))
    if field == "choice":
        d["mask"] ^= 1
    elif field == "handoff":
        d["handoff"]["six"] = 0
    elif field == "rng":
        d["final"]["subset"]["rng"] = "different"
    elif field == "timing":
        d["rows"][1]["gpu_ms"] = float("inf")
    elif field == "replay":
        d["replay"]["subset"] = d["replay"]["six"]
    elif field == "mask_seed":
        d["task"]["mask_seed"] += 1
    else:
        d["extra"]["start"] = 0
    with pytest.raises(AssertionError):
        transfer.check(d, "muon", 911, mask, hashes, base)
