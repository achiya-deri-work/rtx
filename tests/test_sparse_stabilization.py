"""CPU checks of paired comparisons, rejected mismatches and unfinished runs."""

import json

import pytest

from benchmarks.report_sparse_stabilization import audit, report, summarize
from benchmarks.run_sparse_stabilization import ARMS, SEEDS, result


def study(seed, arm, variant):
    # Variant improves every readout by 0.1 and halves the 0.02 NVFP4 gap.
    loss = 1 + (0.02 if arm == "fixed" else 0)
    if variant != "rms":
        loss -= 0.11 if arm == "fixed" else 0.1
    rows = []
    for i in range(7):
        observed = {"loss": loss if i else 2.0, "accuracy": 0.5}
        row = {"step": 100 * i, "native": observed, "common": observed}
        if i:
            row.update(
                train_loss=loss,
                grad_norm_mean=1.0,
                grad_norm_max=2.0,
                clipped=35,
                peak_allocated=12345,
            )
        if i >= 2:
            row["tokens_per_second"] = 98765.0
        if i == 6:
            for key in ("qkv_range", "out_range"):
                row[key] = {"elements": 16 * 8192 * 768 * 6, "amax": 7.0, "over14": 0}
        rows.append(row)
    return {
        "optimizer": "AdamW",
        "seed": seed,
        "steps": 600,
        "batch": 16,
        "seq": 512,
        "stack": True,
        "width": 768,
        "prenorm": variant,
        "qk_norm": True,
        "sink": False,
        "projections": arm,
        "mlp": ("eden" if arm == "fixed" else arm) + "_sparse_situ",
        "params": 100,
        "init_hash": str(seed),
        "train_hash": "train",
        "validation_hash": "held",
        "tokens_hash": "tokens",
        "device": "test",
        "torch": "test",
        "experts": {
            "count": 32,
            "hidden": 128,
            "shared": 768,
            "top_k": 4,
            "capacity": 1024,
            "pool": 8192,
        },
        "optim_recipe": {
            "lr": 0.0003,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "clip": 1.0,
            "muon": None,
        },
        "records": rows,
    }


def test_sparse_paired_summary(tmp_path):
    for variant in ("rms", "dyt"):
        for arm in ARMS:
            for seed in SEEDS:
                path = result(tmp_path, False, variant, arm, seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(study(seed, arm, variant)))
    done, matched, summary = summarize(audit(tmp_path))
    assert (len(done), len(matched), len(summary)) == (18, 6, 2)
    assert summary[1]["interaction_mx_loss"] == pytest.approx(-0.01)
    assert summary[1]["interaction_bf16_loss_negative"] == 3
    assert report(tmp_path) == (18, 126)
    assert "__DATA__" not in (tmp_path / "index.html").read_text()
    data = json.loads(path.read_text())
    data["records"].pop()
    path.write_text(json.dumps(data))
    done, matched, summary = summarize(audit(tmp_path))
    assert (len(done), len(matched), len(summary)) == (17, 5, 1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("init_hash", "bad"),
        ("train_hash", "bad"),
        ("sink", True),
        ("mlp", "mx_sparse_situ"),
    ],
)
def test_reject_unmatched(tmp_path, field, value):
    for arm in ARMS:
        r = study(711, arm, "rms")
        path = result(tmp_path, False, "rms", arm, 711)
        path.parent.mkdir(parents=True, exist_ok=True)
        if arm == "fixed":
            r[field] = value
        path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        audit(tmp_path)
