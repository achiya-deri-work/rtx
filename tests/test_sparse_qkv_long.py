"""No GPU, corpus or real checkpoints needed for comparison integrity checks."""

import json
import os

import pytest

from benchmarks.sparse_qkv_long import ARMS, STEPS, paired_run


def test_qkv_matches_recipe_and_clips_comparison_to_earliest_finish(tmp_path):
    for arm, (qkv, warp) in ARMS.items():
        dest = tmp_path / "841" / arm
        path = dest / "swiglu"
        path.mkdir(parents=True)
        scale = 0.9 if arm == "D" else 1
        cfg = {
            "arm": "swiglu",
            "seed": 841,
            "qkv": qkv,
            "warp_norm": warp,
            "attention": "mxfp8",
            "execution": "compact",
            "outer_scales": "hybrid",
            "steps": 12000,
            "device": "0",
            "initial": "same",
            "validation": "same",
            "data_offsets": "same",
            "source": "same",
            "corpus_sha256": "same",
        }
        (path / "config.json").write_text(json.dumps(cfg))
        (path / "done.json").write_text(
            json.dumps(
                {
                    "steps": 12000,
                    "stream": "12000",
                    "bits": 1.0,
                    "accuracy": 0.8,
                    "train_seconds": 240 * scale,
                    "wall_seconds": 300 * scale,
                    "peak_allocated": 200,
                    "allocation_retries": 0,
                }
            )
        )
        rows = []
        for step in range(0, 12001, 500):
            rows.append(
                {
                    "step": step,
                    "stream": str(step),
                    "tokens": step * 7680,
                    "outer/range_violations": 0,
                    "val/bits": 2 - step / 12000,
                    "val/accuracy": 0.8,
                    "speed/train_s": step / 50 * scale,
                    "train/mask": 0.15,
                    "train/lr": 0.01,
                }
            )
        (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        for step in STEPS:
            f = path / f"step-{step}.pt"
            f.touch()
            t = 10000 + step / 40 * scale
            os.utime(f, (t, t))
        one = {"bits": 1.0, "accuracy": 0.8, "targets": 32351}
        scores = {str(s): {"step": s, "native": one, "bf16_qkv": one} for s in STEPS}
        scores["best"] = scores["12000"]
        (dest / "scores.json").write_text(
            json.dumps({"scores": scores, "documents": 420, "stream": "unchanged"})
        )
    report = paired_run(tmp_path, 841)
    assert report["A"]["matched_wall_seconds"] == 270
    assert report["A"]["matched_wall_val_bits"] == pytest.approx(1.1)
    assert report["D"]["matched_wall_val_bits"] == pytest.approx(1.0)
    assert report["A"]["matched_time_step"] == pytest.approx(10800)
    log = tmp_path / "841/D/swiglu/metrics.jsonl"
    log.write_text(log.read_text().replace('"stream": "500"', '"stream": "wrong"'))
    with pytest.raises(ValueError, match="Control mismatch"):
        paired_run(tmp_path, 841)
