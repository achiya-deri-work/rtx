"""Audit equal data, configuration, timing and held-out transfer results."""

import json

import pytest

from benchmarks.report_situ_transfer import ROOT, check, report


def test_rebuild(tmp_path):
    report(ROOT, tmp_path)
    for table in ("seeds", "summary", "curves", "groups", "early", "training"):
        file = table + ".csv"
        assert (tmp_path / file).read_bytes() == (ROOT / file).read_bytes()


@pytest.mark.parametrize(
    "field",
    [
        "arm",
        "rng",
        "counts",
        "order",
        "steps",
        "history",
        "holdout",
        "finite",
        "timing",
    ],
)
def test_reject(field):
    d = json.loads((ROOT / "muon751.json").read_bytes())
    if field == "arm":
        d["choice"] = "n1"
    elif field == "rng":
        d["final"]["n2"]["rng"] = "changed"
    elif field == "counts":
        d["counts"]["n2"]["span"]["gate"] = 0
    elif field == "order":
        d["rows"].reverse()
    elif field == "steps":
        d["rows"][0]["step"] += 1
    elif field == "history":
        d["history"]["s16"].pop()
    elif field == "holdout":
        d["extra"]["start"] = 0
    elif field == "finite":
        d["final"]["n2"]["common"][0] = float("nan")
    else:
        d["pairs"]["mx_to_n2"]["groups"][0] += 0.1
    with pytest.raises(AssertionError):
        check(d, "muon", 751)


def test_prefix_is_mx(tmp_path):
    from benchmarks.report_situ_transfer import early

    control = (ROOT / "adamw751.json").read_bytes()
    (tmp_path / "adamw751.json").write_bytes(control)
    path = "early_adamw751.json"
    doc = json.loads((ROOT / path).read_bytes())
    doc["history"][11][0] += 0.001
    (tmp_path / path).write_text(json.dumps(doc))
    with pytest.raises(AssertionError):
        early(tmp_path, "adamw", 751, json.loads(control))


def test_archived_source():
    from hashlib import sha256
    from pathlib import Path

    import benchmarks.report_rounding_width as width

    doc = json.loads((ROOT / "muon751.json").read_bytes())
    assert (
        doc["source"]["masked_situ_transfer.py"]
        == sha256((ROOT / "masked_situ_transfer.py.txt").read_bytes()).hexdigest()
    )
    with pytest.raises(AssertionError):
        width.check_source(Path("rtx/experimental_dense_inductor.py"), "0" * 64)
