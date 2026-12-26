"""Keep forward-only packing trials separate from optimizer-prepared updates."""

import csv
import json
from statistics import median

import pytest

from benchmarks import report_situ_pair_peak as report


def test_h128_weight_scope():
    rows = list(report.rows())
    with (report.ROOT / "pair_peak/scores.csv").open() as f:
        table = list(csv.reader(f))[1:]
    assert table == [list(map(str, row)) for row in rows]
    results = {}
    for e, n, _, _, gpu, weight, variant, base, phase, _, weakest, _, _ in rows:
        if weight == "fresh_square":
            assert phase != "total"
        if base == "mx" and phase in ("forward", "backward"):
            results[e, n, gpu, weight, variant, phase] = weakest >= 1.35
    for gpu in (0, 1):
        for e, n, weight, variant in (
            (64, 4096, "adamw_prepared", "compact"),
            (128, 8192, "muon_prepared", "double" if gpu else "full"),
        ):
            for phase in ("forward", "backward"):
                assert results[e, n, gpu, weight, variant, phase]
                assert results[e, n, gpu, "fresh_square", "pair", phase] == (
                    phase == "backward"
                )
        for n in (4096, 8192):
            assert results[32, n, gpu, "adamw_prepared", "fused_dx", "backward"] == (
                n == 8192
            )


def test_mislabeled_arms_are_rejected(tmp_path):
    data = json.loads((report.ROOT / "pair_peak/pch0.json").read_text())
    target = tmp_path / "bad.json"
    data["optimizer_included"] = True
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="optimizer"):
        list(report.fresh(target, 0))
    data["optimizer_included"] = False
    data["reverse"] = True
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="order"):
        list(report.fresh(target, 0))


def test_prepared_recheck_reproduces_both_passes():
    root = report.ROOT / "pair_peak/recheck"
    with (root / "timing.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for experts in (64, 128):
        for gpu in (0, 1):
            result = json.loads((root / f"e{experts}_gpu{gpu}.json").read_text())
            assert result["shape"][0] == experts and result["reverse"] == bool(gpu)
            for i, phase in enumerate(("forward", "backward")):
                (row,) = (
                    r
                    for r in rows
                    if int(r["experts"]) == experts
                    and int(r["device"]) == gpu
                    and r["control"] == "mx"
                    and r["phase"] == phase
                )
                writer = result.get("winner", "compact")
                assert row["writer"] == writer
                if experts == 64:
                    groups = [
                        {
                            k: [x["ms"] for x in g if x["key"] == k]
                            for k in ("mx", writer)
                        }
                        for g in result["groups"]
                    ]
                else:
                    groups = result["pairs"]["mx"]
                assert len(groups) == 4
                for j, group in enumerate(groups, 1):
                    mx, nv = (
                        median(t[i] * 1000 for t in group[k]) for k in ("mx", writer)
                    )
                    assert float(row[f"group{j}"]) == mx / nv >= 1.35


def test_deferred_banks():
    root = report.ROOT / "pair_peak/deferred"
    coverage = set()
    for path in root.glob("*.json"):
        d = json.loads(path.read_text())
        assert d["nv"] == "pair, both transposes in backward with dy dependency"
        for case in d["cases"]:
            e = case["shape"][0]
            assert (e, d["device"]) not in coverage
            coverage.add((e, d["device"]))
            assert case["mx"]["family"] == "grouped_prepared"
            assert set(case["pairs"]) == {"prior", "mx"}
            for base, pair in case["pairs"].items():
                labels = ("nv", base) if d["reverse"] else (base, "nv")
                assert pair["replays_per_sample"] == 16
                for group, order, ratios in zip(
                    pair["groups"], report.ORDERS, pair["ratios"], strict=True
                ):
                    assert [s[0] for s in group] == [labels[c == "B"] for c in order]
                    for i, speed in enumerate(ratios, 1):
                        assert speed == median(
                            s[i] for s in group if s[0] == base
                        ) / median(s[i] for s in group if s[0] == "nv")
                assert pair["speed"] == [
                    1 / median(1 / v for v in col)
                    for col in zip(*pair["ratios"], strict=True)
                ]
    devices = {gpu for _, gpu in coverage}
    assert len(devices) == 2
    assert coverage == {(e, gpu) for e in (64, 128) for gpu in devices}
