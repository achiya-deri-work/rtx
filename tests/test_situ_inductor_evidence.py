"""Recalculate measured gains from registered E32 backward observations."""

import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import pytest

from benchmarks.compare_situ_backward import ORDERS
from rtx.experimental_situ_inductor import e32_schedule

ROOT = (
    Path(__file__).resolve().parents[1]
    / "docs/nvfp4_goal/quant_prep/e32_decoder/registered"
)


@pytest.mark.parametrize("mode", ["fresh", "published", "fresh_gpu1"])
def test_layer_comparisons(mode):
    study = json.loads((ROOT / f"{mode}.json").read_text())
    assert len(study["runs"]) == 2
    for tokens, run in zip((8192, 4096), study["runs"], strict=True):
        assert run["shape"] == [32, tokens // 8, 4, 512, 128]
        assert run["published"] == (mode == "published")
        assert run["counts"] == {
            "routed": 1,
            "gate": 1,
            "down": 1,
            "bytes": tokens * 1152,
        }
        assert set(run["pairs"]) == {"prior", "mx"}
        for name, comparison in run["pairs"].items():
            assert comparison["replays_per_sample"] == 16
            ratios = []
            for group, order in zip(comparison["groups"], ORDERS, strict=True):
                a, b = (name, "nv")[:: -1 if run["reverse"] else 1]
                assert [r[0] for r in group] == [
                    a if letter == "A" else b for letter in order
                ]
                ratios.append(
                    [
                        median(r[j] for r in group if r[0] == name)
                        / median(r[j] for r in group if r[0] == "nv")
                        for j in (1, 2, 3)
                    ]
                )
            for expected, actual in zip(ratios, comparison["ratios"], strict=True):
                assert actual == pytest.approx(expected)
            speed = [1 / median(1 / r for r in rs) for rs in zip(*ratios, strict=True)]
            assert comparison["speed"] == pytest.approx(speed)
            if name == "prior":
                assert all(row[1] > 1 and row[2] > 1 for row in ratios)
            else:
                assert all(row[0] < 1.35 for row in ratios)
                assert all((row[1] >= 1.35) == (tokens == 8192) for row in ratios)


@pytest.mark.parametrize(
    "tokens,optimizer,filename",
    [
        (4096, "adamw", "decoder4.json"),
        (8192, "adamw", "decoder8.json"),
        (8192, "adamw", "decoder8_gpu1.json"),
        (8192, "muon", "muon8.json"),
    ],
)
def test_complete_updates(tokens, optimizer, filename):
    r = json.loads((ROOT / filename).read_text())
    assert r["opt"] == optimizer
    assert r["registered"] and not r["generic"] and r["control"] == "prior"
    assert r["tokens"] == tokens and r["steps"] == 524 and r["depth"] == 6
    assert r["plans"]["publish"]["nv"] == asdict(e32_schedule(tokens))
    assert r["history"]["prior"] == r["history"]["publish"]
    assert len(r["history"]["prior"]) == r["steps"]
    assert r["counts"]["publish"] == {
        "routed": 6,
        "gate": 6,
        "down": 6,
        "bytes": tokens * 1152 * 6,
    }
    assert [item["step"] for item in r["checks"]] == [12, 140, 268, 396, 524]
    for item in r["checks"]:
        assert item["validation"]["publish"] == item["validation"]["prior"]
    ratios = [median(g["prior"]) / median(g["publish"]) for g in r["groups"]]
    assert len(ratios) == 4 and r["gain"] == pytest.approx(
        1 / median(1 / v for v in ratios)
    )


def test_cache_roundtrip():
    first, second = (
        json.loads((ROOT / f"{name}.json").read_text()) for name in ("cold", "reload")
    )
    assert not first["reload"] and second["reload"]
    assert first["counts"] == {"gate": 1, "down": 1, "routed": 1, "bytes": 8192 * 1152}
    assert not second["counts"] and second["cache_hits"] >= 2
    assert all(first[k] == second[k] for k in ["seeds", "tokens", "device", "torch"])
