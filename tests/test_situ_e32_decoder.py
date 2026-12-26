"""Verify the multi-bank E32 training comparisons from their individual samples."""

import json
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/e32_decoder"


def read(name, device):
    return json.loads((ROOT / f"{name}{device}.json").read_text())


@pytest.mark.parametrize(
    "name,opt,tokens",
    [("init", "adamw", 8192), ("floor", "adamw", 4096), ("mun", "muon", 8192)],
)
def test_e32_decoder(name, opt, tokens):
    before, mx = read(name, 0), read(name, 1)
    assert before["device"] != mx["device"]
    assert before["control"] == "prior" and mx["control"] == "mx"
    for key in ("data", "validation", "init", "seed", "torch"):
        assert before[key] == mx[key]
    assert before["plans"]["publish"] == mx["plans"]["publish"]
    assert before["history"]["prior"] == before["history"]["publish"]
    assert before["history"]["publish"] == mx["history"]["publish"]
    assert before["plans"]["prior"]["gemms"] == {}
    assert mx["plans"]["mx"]["mx"] == mx["mx"]
    for a, b in zip(before["checks"], mx["checks"], strict=True):
        assert a["validation"]["prior"] == a["validation"]["publish"]
        assert a["validation"]["publish"] == b["validation"]["publish"]
    for run in (before, mx):
        assert run["tokens"] == tokens and run["opt"] == opt
        assert run["depth"] == 6 and run["params"] == 49_106_700
        assert run["shape"] == [32, tokens // 8, 4, 512, 128]
        assert run["counts"] == {
            "publish": {"routed": 6, "gate": 6, "down": 6, "bytes": 6 * 1152 * tokens}
        }
        assert run["steps"] == 524
        assert [v["step"] for v in run["checks"]] == [12, 140, 268, 396, 524]
        assert len(run["ratios"]) == len(run["groups"]) == 4
        ref = run["control"]
        for key in (ref, "publish"):
            assert len(run["history"][key]) == 524
            assert len(run["phase_ms"][key]) == 16
            assert all(len(row) == 3 and min(row) > 0 for row in run["phase_ms"][key])
        for ratio, group in zip(run["ratios"], run["groups"], strict=True):
            assert len(group[ref]) == len(group["publish"]) == 4
            assert ratio == pytest.approx(median(group[ref]) / median(group["publish"]))
        assert run["gain"] == pytest.approx(1 / median([1 / x for x in run["ratios"]]))
