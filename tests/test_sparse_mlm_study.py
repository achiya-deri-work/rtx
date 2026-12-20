"""Experiment controls for the paired sparse encoder benchmark."""

import json

import numpy as np
import pytest
import torch

from benchmarks.sparse_mlm_report import compare
from benchmarks.train_moe_precision import windows
from benchmarks.train_sparse_mlm import DEPTH, TOKENS, D, E, Encoder, H, K


def test_active_parameter_budget():
    with torch.device("meta"):
        model = Encoder("situ")
    count = sum(p.numel() for p in model.parameters())
    assert count == 302625040
    assert count - 3 * D * H * (E - K) * DEPTH == 38383888
    assert TOKENS * K == E * 512


def test_fixed_document_windows():
    data = np.zeros(2100000, dtype=np.uint16)
    data[99999] = 256
    a, val = windows(data, 4, 3, 1, tokens=TOKENS)
    b, other = windows(data, 4, 3, 2, tokens=TOKENS)
    assert a != b and val == other
    assert max(a + b) + TOKENS <= 100000 <= min(val)
    assert all(256 not in data[i : i + TOKENS] for i in a + b + val)


def test_pairing_never_compares_different_steps_or_masks(tmp_path):
    for i, arm in enumerate(("swiglu", "situ")):
        d = tmp_path / arm
        d.mkdir()
        (d / "config.json").write_text(
            json.dumps({"arm": arm, "device": str(i), "tokens": 100, "initial": "same"})
        )
        with (d / "metrics.jsonl").open("w") as f:
            for step in range(1, 3 + i):
                for r in (
                    {"train/loss": 2.0},
                    {"val/bits": 1.0 + i / 8, "val/accuracy": 0.5, "stream": "matched"},
                ):
                    f.write(json.dumps({"step": step, **r}) + "\n")
    history, stats = compare(tmp_path)
    assert history["situ"][1][1]["train/loss"] == 2.0
    assert [p["step"] for p in stats["paired_evals"]] == [1, 2]
    assert stats["paired_evals"][-1]["bits_delta"] == 0.125
    path = tmp_path / "situ" / "metrics.jsonl"
    path.write_text(path.read_text().replace("matched", "different"))
    with pytest.raises(ValueError, match="stream"):
        compare(tmp_path)


@pytest.mark.parametrize("precision", ["bf16", "mxfp8", "nvfp4"])
def test_precision_keeps_parameter_budget(precision):
    with torch.device("meta"):
        model = Encoder("silu", precision)
    assert sum(p.numel() for p in model.parameters()) == 302625040
    if precision == "mxfp8":
        from rtx.autotune.moe import rejection

        cfg = model.blocks[0].cfg
        assert cfg.gate_up_state == "bf16" and cfg.save_expert_output
        assert rejection(cfg, (TOKENS, D, E, TOKENS * K // E, K, H)) is None


def test_match_across_expert_formats():
    from benchmarks.sparse_precision_report import check_pair

    def record(arm):
        return (
            {
                "arm": arm,
                "forward": arm,
                "backward": arm,
                "gate_scale": None,
                "seed": 42,
                "initial": "init",
            },
            {1: {"val/bits": 0.9, "stream": "same"}},
        )

    records = {a: record(a) for a in ("bf16", "mxfp8")}
    check_pair(records)
    records["mxfp8"][1][1]["stream"] = "bad"
    with pytest.raises(ValueError, match="mask stream"):
        check_pair(records)
    records["mxfp8"][0]["backward"] = "bf16"
    with pytest.raises(ValueError, match="precision policy"):
        check_pair(records)


def test_seed_mean_only_uses_complete_quartets():
    from benchmarks.sparse_precision_report import ARMS, averages

    def view(loss, delta):
        summary = {}
        for a in ARMS:
            score = loss + (delta if a != "bf16" else 0)
            summary[a] = {
                "status": "complete",
                "step": 1,
                "last_bits": score,
                "last_accuracy": 0.8,
                "holdout_bits": score,
                "holdout_accuracy": 0.8,
                "common_bits": score,
                "common_accuracy": 0.8,
                "median_tok_s": 100,
                "peak_gib": 6,
            }
        return {
            "summary": summary,
            "series": {a: [{"step": 1, "train/bits": loss}] for a in ARMS},
        }

    views = {"1": view(1, 0.25), "2": view(2, -0.25), "3": view(12, 3)}
    views["3"]["summary"]["bf16"]["status"] = "running"
    avg = averages(views)
    assert avg["series"]["bf16"][0]["train/bits"] == 1.5
    assert avg["summary"]["mxfp8"]["last_bits_paired"] == [0.25, -0.25]
    assert avg["summary"]["mxfp8"]["last_bits_paired_sd"] == pytest.approx(
        2**0.5 * 0.25
    )
