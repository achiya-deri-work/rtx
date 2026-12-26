"""Check E36 routing and prevent changes of numerical policy in paired runs."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.eden_banks import POLICIES, check, file, paired, settings
from benchmarks.eden_sparse import SparseSiTU
from benchmarks.report_eden_banks import contrast, limits
from rtx.models import DecoderConfig, DecoderOnlyTransformer

STUDY = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/e36"


@pytest.mark.parametrize("opt", ["adamw", "muon"])
def test_selected_layer_replay(opt):
    from benchmarks.report_situ_layer import report

    root = STUDY.parent / "training_tuning" / "e36"
    result = report(root / opt, opt)
    assert result == json.loads((root / "summary.json").read_text())[opt]
    for name in ("routed", "shared"):
        timing = result[name]
        assert timing["best_trial"] == timing["selected_trial"]
        assert timing["groups_fastest"] == 4
        assert timing["max_relative_l2"] == 0
    assert result["paired_limits"]["within"] == (opt == "muon")


@pytest.mark.parametrize("key", POLICIES)
def test_actual_experts(key):
    a = settings(STUDY, "muon", key, 600)
    cfg = DecoderConfig(
        vocab_size=257,
        max_seq_len=512,
        num_layers=6,
        hidden_size=768,
        intermediate_size=1280,
        num_attention_heads=12,
        mlp_activation="situ",
    )
    model = DecoderOnlyTransformer(cfg, device="meta")
    for layer in model.layers:
        b = layer.mlp = SparseSiTU(
            layer.mlp, a.projections, tokens=a.batch * a.seq, **a.bank
        )
        assert b.capacity == 1280 and b.router.top_k == 6
        assert b.fixed_weight_scale == (key == "constant")
        assert b.plan.overlap_scan == "gate"
        assert b.cfg.prepared.gate_up.tile_n == 64
        assert (
            json.loads(json.dumps(b.cfg.to_dict()))
            == json.loads((STUDY / "breg0.json").read_text())[0]["mx"]
        )
    assert sum(p.numel() for p in model.parameters()) == 88999692


def test_policy_immutable():
    raw = json.loads(file(STUDY, "muon", "constant", 711).read_text())
    base = json.loads(file(STUDY, "muon", "dynamic", 711).read_text())

    def verify(item):
        return check(item, "muon", "constant", 711, 600, raw["bank_source"])

    verify(raw)
    paired([base, raw])
    for key, value in (
        ("top_k", 4),
        ("capacity", 1024),
        ("nv_fixed_weight_scale", False),
    ):
        copy = deepcopy(raw)
        copy["experts"][key] = value
        with pytest.raises(ValueError):
            verify(copy)
    copy = deepcopy(raw)
    copy["records"][-1]["bank_ranges"]["up"]["tiles"] -= 1
    with pytest.raises(ValueError):
        verify(copy)
    copy = deepcopy(raw)
    copy["train_hash"] = "other"
    with pytest.raises(ValueError):
        paired([base, copy])
    assert contrast(raw, raw)["loss"] == 0
    assert contrast(raw, raw)["speedup"] == 1


def test_limits_use_seed_variation_and_both_directions():
    bounds = {"loss": 0.01, "accuracy_pp": 0.5}
    rows = [{"seed": i, "loss": 0.0, "accuracy_pp": 0.0} for i in (711, 712, 713)]
    assert limits(rows, bounds)["within"]
    rows[2]["accuracy_pp"] = -0.5
    assert not limits(rows, bounds)["within"]
    rows[2].update(accuracy_pp=0.0, loss=0.01)
    assert not limits(rows, bounds)["within"]
    with pytest.raises(ValueError):
        limits(rows[:2], bounds)


@pytest.mark.parametrize("gpu", [0, 1])
def test_measured_schedule_and_cache_record(gpu):
    from benchmarks.compare_situ_mx import speed

    (timed,) = json.loads((STUDY / f"breg{gpu}.json").read_text())
    assert timed["shape"] == [36, 1280, 6, 768, 128]
    for key in ("fixed_comparison", "mx_comparison"):
        cell = timed[key]
        ratios, gain = speed(cell["groups"])
        assert cell["ratios"] == ratios and gain == cell["speedup"]
        assert len(ratios) == 4 and cell["replays_per_sample"] == 12
    cold, reload = (
        json.loads((STUDY / f"btune{gpu}{suffix}.json").read_text())
        for suffix in ("", "_reload")
    )
    assert cold["trials"] == reload["trials"]
    assert len(cold["trials"]) == 16
    seen = set()
    for key in ("dynamic", "constant"):
        initial = cold["results"][key]
        cached = reload["results"][key]
        context = initial["context"]
        assert context not in seen and cached["context"] == context
        seen.add(context)
        assert cached["plan"] == initial["plan"] == timed["plan"]
        assert initial["cold_trials"] == 8 and cached["cold_trials"] == 0
        trials = [s for s in cold["trials"] if s["context"] == context]
        assert len(trials) == 8 and all(s["status"] == "ok" for s in trials)
        assert any(t["plan"] == initial["plan"] for t in trials)
        for record in (initial, cached):
            assert record["relative_l2"] == [[0.0] * 5] * 2
