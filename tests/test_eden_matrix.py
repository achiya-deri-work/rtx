"""CPU guards for the model and learning comparison before scheduling GPU work."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.eden_matrix import MODELS, SEEDS
from benchmarks.report_eden_matrix import interpolate
from benchmarks.run_eden_matrix import COUNTS, checked, margins, match


def test_model_counts():
    from benchmarks.eden_sparse import SparseSiTU
    from benchmarks.train_eden_projection import Projection
    from rtx.models import DecoderConfig, DecoderOnlyTransformer

    for name, s in MODELS.items():
        cfg = DecoderConfig(
            vocab_size=257,
            max_seq_len=s.seq,
            num_layers=s.depth,
            hidden_size=s.d,
            intermediate_size=s.intermediate,
            num_attention_heads=s.heads,
            mlp_activation="situ",
        )
        model = DecoderOnlyTransformer(cfg, device="meta")
        for layer in model.layers:
            if s.experts:
                layer.mlp = SparseSiTU(layer.mlp, "bf16", tokens=s.tokens, **s.bank)
                assert layer.mlp.capacity % 128 == 0
                assert layer.mlp.square == (s.hidden == 128)
            for op in (layer.self_attn.qkv_proj, layer.self_attn.out_proj):
                Projection(op, "mx", True, tokens=s.tokens)
        total = sum(t.numel() for t in model.parameters())
        assert COUNTS[name] == (
            total,
            total - s.depth * 3 * s.d * max(0, s.experts - 4) * s.hidden,
        )


def test_compare_guards():
    p = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/stabilization/sparse"
    rows = [
        checked(
            json.loads((p / f"mx-{seed}.json").read_text()),
            "moe82",
            "adamw",
            "mx",
            seed,
        )
        for seed in SEEDS
    ]
    assert margins(rows)["loss"] > 0
    with pytest.raises(ValueError, match="three"):
        margins(rows[:2])
    for key in ("init_hash", "validation_hash", "train_hash", "tokens_hash"):
        wrong = deepcopy(rows[0])
        wrong[key] = "wrong"
        with pytest.raises(ValueError):
            match([*rows, wrong])
    wrong = deepcopy(rows[0])
    wrong["records"][0]["common"]["loss"] += 0.1
    with pytest.raises(ValueError, match="common"):
        match([*rows, wrong])
    with pytest.raises(ValueError):
        checked(rows[0], "moe82", "adamw", "fixed", SEEDS[0])


def test_interpolate():
    rows = [(0, 100, 1.25, 65), (2, 200, 1.15, 66), (6, 300, 1.05, 70)]
    assert interpolate(rows, 4) == pytest.approx((250, 1.10, 68))
    with pytest.raises(ValueError):
        interpolate(rows, 7)


def test_equal_time_integrates_all_knots():
    from benchmarks.eden_time_sensitivity import gaps

    mx = [(0, 100, 3.0, 0.0), (1, 200, 2.0, 0.0), (4, 300, 1.0, 0.0)]
    nv = [(0, 100, 3.0, 0.0), (2, 200, 2.0, 0.0), (3, 300, 1.0, 0.0)]
    stats = gaps(mx, nv)
    # Gaps at 0, 1, 2 and 3 seconds are 0, 1/2, 1/3 and -1/3.
    assert stats["mean_gap_step"] == 0
    assert stats["mean_gap_time"] == pytest.approx(2 / 9)
    assert stats["last_gap_time"] == pytest.approx(-1 / 3)


def test_full_depth_plan_residency(monkeypatch):
    from benchmarks.run_eden_matrix import worker_environment

    key = "RTX_ROUTING_HARD_CACHE_ENTRIES"
    fallback = "RTX_ROUTING_RUNNER_CACHE_ENTRIES"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv(fallback, raising=False)
    assert worker_environment("moe1b")[key] == "12"
    for name in ("moe307", "moe82", "dense32", "dense1024"):
        assert key not in worker_environment(name)
    monkeypatch.setenv(fallback, "16")
    assert key not in worker_environment("moe1b")
    monkeypatch.setenv(key, "24")
    assert worker_environment("moe1b")[key] == "24"
