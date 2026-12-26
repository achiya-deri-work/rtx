"""Recompute the trained SiTU prefill scorecard from independent graph timings."""

import csv

import pytest

from benchmarks import report_inline_prefill as study


def test_prefill_scores(tmp_path):
    study.report(study.DEST, tmp_path)
    assert (tmp_path / "sharing.csv").read_bytes() == (
        study.DEST / "sharing.csv"
    ).read_bytes()
    for stem, count in (("scores", 30), ("fixed", 12), ("rotating", 24), ("plans", 12)):
        path = tmp_path / f"{stem}.csv"
        assert path.read_bytes() == (study.DEST / path.name).read_bytes()
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count
        assert {(r["optimizer"], r["tokens"]) for r in rows} == {
            (opt, str(n)) for n in study.SIZES for opt in ("adamw", "muon")
        }
        if stem == "fixed":
            assert all(int(r["wins"]) == 4 and float(r["weakest"]) > 1 for r in rows)


@pytest.mark.parametrize("field", ["arm", "group", "us"])
def test_prefill_detects_corrupt_pair(field):
    row = study.read(study.DEST / "timing0.json")["timings"][0]
    row["samples"][0][field] = {"arm": "unknown", "group": 2, "us": float("nan")}[field]
    with pytest.raises(ValueError):
        study.ratio([row], False)


@pytest.mark.parametrize("i", [0, 1])
def test_input_sharing(i):
    from statistics import median

    d = study.read(study.DEST / f"sharing{i}.json")
    assert d["reverse"] == bool(i)
    assert d["device"] == study.read(study.DEST / f"timing{i}.json")["meta"]["device"]
    assert set(d["rows"]) == {"128", "512", "1024"}
    for row in d["rows"].values():
        times = row["us"]
        assert len(times) == 9 and all(
            len(v) == 10 and min(v) > 0 for v in times.values()
        )
        assert set(row["selected"]) == {"separate", "scan", "pack"}
        for kind, choice in row["selected"].items():
            assert choice.startswith(kind)
            assert median(times[choice]) == min(
                median(v) for k, v in times.items() if k.startswith(kind)
            )
        for g, order in zip(row["groups"], study.base.profile.ORDERS, strict=True):
            if i:
                order = order.translate(str.maketrans("AB", "BA"))
            assert g["order"] == order
            for kind in ("scan", "pack"):
                assert len(g[kind]) == 8 and all(
                    0 < val < float("inf") for val in g[kind]
                )


def test_joint_selection(tmp_path):
    from benchmarks.report_inline_reuse import report

    report(study.DEST, tmp_path)
    assert (tmp_path / "joint.csv").read_bytes() == (
        study.DEST / "joint.csv"
    ).read_bytes()
    with (tmp_path / "joint.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18
    for row in rows:
        assert row["sharing"] == ("pack1" if row["tokens"] == "128" else "pack2")
