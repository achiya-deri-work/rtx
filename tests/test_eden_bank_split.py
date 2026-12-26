"""Projection precision, paired data and full-step timing invariants."""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from benchmarks.eden_bank_split import SPLIT, SplitProjection, validate
from benchmarks.profile_eden_bank_step import CASES, ORDERS, plans, sequence
from benchmarks.report_eden_bank_split import audit, effects

BASE = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal"
ROOT = BASE / "e36_split"


@pytest.mark.parametrize("case", SPLIT)
@pytest.mark.parametrize("n", [768, 2304])
def test_evaluation_restores_native(case, n):
    layer = torch.nn.Linear(768, n, bias=False, device="meta", dtype=torch.bfloat16)
    x = torch.empty(15, 512, 768, device="meta", dtype=torch.bfloat16)
    m = SplitProjection(layer, case, True, False, 7680)
    fixed = (case == "qkv") == (n == 2304)
    with (
        patch("benchmarks.train_eden_projection.mxfp8_linear") as mx,
        patch("benchmarks.train_eden_projection.eden_projection") as nv,
    ):
        m(x)
        m.mode = "bf16"
        assert m(x).shape == (15, 512, n)
        m.mode = case
        m(x)
        assert nv.call_count == (2 if fixed else 0)
        assert mx.call_count == (0 if fixed else 2)
        if fixed:
            assert nv.call_args.kwargs == {
                "packing": "fixed",
                "joint_dy": True,
                "k128": True,
                "dw_tile": "",
                "join": False,
                "fused_peaks": False,
            }
        else:
            assert mx.call_args.kwargs["autotune"] is False
            assert (
                mx.call_args.kwargs["backward_config"].quant_schedule == "vector_quad"
            )
    assert layer.weight is m.weight


def test_exposure_and_initialization():
    runs = audit(BASE, ROOT)
    assert len(runs) == 24
    key = ("muon", "o", 711)
    ref = runs["muon", "mx", 711]
    for field in (
        "init_hash",
        "validation_hash",
        "tokens_hash",
        "split_driver",
        "projections",
    ):
        with pytest.raises(ValueError):
            validate({**runs[key], field: "bad"}, ref, *key)
    bad = deepcopy(runs[key])
    bad["native_modes"][0] = "fixed"
    with pytest.raises(ValueError):
        validate(bad, ref, *key)
    r = effects(1.0, 1.1, 1.2, 1.35)
    assert r["qkv_mean"] == pytest.approx(0.125)
    assert r["o_mean"] == pytest.approx(0.225)
    assert r["interaction"] == pytest.approx(0.05)
    assert r["o_minus_qkv"] == pytest.approx(0.1)


def test_four_way_interleaving():
    for i, order in enumerate(ORDERS):
        keys = list(sequence(order, i))
        assert len(keys) == 16
        for case in CASES[:-1]:
            assert (
                "".join("A" if k == case else "B" for k in keys if k in (case, "tuned"))
                == order
            )
    choices = plans(BASE)
    assert choices[768]["wide_store"] and not choices[2304]["wide_store"]


@pytest.mark.parametrize("opt", ["adamw", "muon"])
def test_full_update(opt):

    from benchmarks.report_eden_bank_step import analyze

    data = json.loads((ROOT / f"{opt}_step.json").read_text())
    rows = list(analyze(data, BASE, opt))
    assert {x["case"] for x in rows} == set(CASES)
    assert {x["optimizer"] for x in rows} == {opt} and all(
        x["optimizer_ms"] > 0 for x in rows
    )
    assert all(
        x["best"] + 1e-12 >= x["tuned_speedup"] >= x["worst"] - 1e-12 for x in rows
    )
    for changed in ["match", "order", "timing", "loss"]:
        bad = deepcopy(data)
        if changed == "match":
            del bad["master_matches"]["1"]
        elif changed == "order":
            bad["samples"][0].reverse()
        elif changed == "timing":
            bad["ms"]["tuned"]["p50"] += 1
        else:
            next(r for r in bad["samples"][1] if r["arm"] == "original")["last"][0] += 1
        with pytest.raises(ValueError):
            list(analyze(bad, BASE, opt))


@pytest.mark.parametrize("gpu", [0, 1])
@pytest.mark.parametrize("variant", ["stune", "sfinal"])
def test_projection_cache(gpu, variant):
    from benchmarks.compare_situ_mx import speed

    cold, hot = (
        json.loads((ROOT / f"{variant}{gpu}{suffix}.json").read_text())
        for suffix in ("", "_reload")
    )
    assert not cold["reload"] and hot["reload"] and cold["trials"] == hot["trials"]
    assert len(cold["trials"]) == 16 and len({r["context"] for r in hot["rows"]}) == 2
    for a, b in zip(cold["rows"], reversed(hot["rows"]), strict=True):
        assert (
            a["shape"] == b["shape"]
            and a["context"] == b["context"]
            and a["plan"] == b["plan"]
        )
        assert a["trials"] == 8 and b["trials"] == 0
        eligible = [
            t
            for t in cold["trials"]
            if t["context"] == a["context"] and t["status"] == "ok"
        ]
        assert len(eligible) == 8
        assert min(t["median_ms"] for t in eligible) == a["ms"]
        assert b["gradient_errors"] == [[0.0, 0.0]] * 2
        assert speed(b["groups"]) == (b["ratios"], b["speedup"])
        assert all(f >= 1.35 and g >= 1.20 for f, g, _ in b["ratios"])
        if variant == "sfinal":
            assert {**a["plan"], "packing": "fixed"} == plans(BASE)[a["shape"][-1]]


@pytest.mark.parametrize("gpu", [0, 1])
def test_peak_pair(gpu):
    from benchmarks.compare_situ_mx import speed

    cold = json.loads((ROOT / f"stune{gpu}.json").read_text())
    pair = json.loads((ROOT / f"pairq{gpu}.json").read_text())
    assert len(pair["attempts"]) == 8
    assert pair["gradient_errors"] == [[0.0, 0.0]] * 2
    first = next(r for r in cold["rows"] if r["shape"][-1] == 2304)
    assert pair["trial"]["context"] == first["context"]
    assert not first["plan"]["fused_peaks"]
    assert pair["trial"]["plan"] == {**first["plan"], "fused_peaks": True}
    groups = [
        [["mx" if k == "prior" else "nv", *v] for k, *v in g] for g in pair["groups"]
    ]
    assert speed(groups) == (pair["ratios"], pair["speedup"])


@pytest.mark.parametrize(
    "m,d,n,sms", [(7680, 768, 2304, 170), (8192, 768, 2304, 170), (4096, 512, 1536, 60)]
)
def test_full_grid_peaks_in_opening(m, d, n, sms):
    from dataclasses import replace

    from rtx.autotune.eden_projection import _plans

    _, candidates = _plans(m, d, n, sms)
    assert len(set(candidates)) == len(candidates)
    assert candidates[0].dw_tile == "64x128"
    for fused in (False, True):
        assert replace(candidates[0], dw_tile="", fused_peaks=fused) in candidates[:7]
