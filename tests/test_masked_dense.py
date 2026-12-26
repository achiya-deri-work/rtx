"""Check control identity, logical Muon matrices and bidirectional readouts."""

import json
from hashlib import sha256

import pytest

from benchmarks.report_masked_dense import ROOT, SHAPES, report, verify


def test_rebuild(tmp_path):
    for width in SHAPES:
        folder = tmp_path / f"d{width}"
        folder.mkdir()
        for path in (ROOT / folder.name).glob("*.json"):
            (folder / path.name).symlink_to(path.resolve())
    report(tmp_path)
    assert (tmp_path / "models.csv").read_bytes() == (ROOT / "models.csv").read_bytes()
    for width in SHAPES:
        for name in (
            "updates.csv",
            "curves.csv",
            "seeds.csv",
            "summary.csv",
            "index.html",
        ):
            path = f"d{width}/{name}"
            assert (tmp_path / path).read_bytes() == (ROOT / path).read_bytes()


@pytest.mark.parametrize(
    "change",
    ("attention", "qk_norm", "tokens", "A", "B", "depth", "screen", "validation"),
)
def test_reject_mismatch(change):
    folder = ROOT / "d512"
    r = json.loads((folder / "adamw741.json").read_text())
    screen = sha256((folder / "plans.json").read_bytes()).hexdigest()
    if change == "validation":
        r["task"]["validation_targets"] += 1
    elif change == "screen":
        r["screen"] = "0" * 64
    else:
        r["recipe"][change] = None
    with pytest.raises(AssertionError):
        verify(r, "adamw", 741, width=512, screen=screen)


@pytest.mark.parametrize("width", SHAPES)
def test_logical_muon_rows(width):
    from benchmarks.compare_situ_published_model import split_rows

    hidden, _ = SHAPES[width]
    assert split_rows("layers.1.mlp.gate_up_proj.weight", 2 * hidden) == hidden
    assert split_rows("layers.1.mlp.down_proj.weight", width) == width
    assert split_rows("layers.1.self_attn.qkv_proj.weight", 3 * width) == 64
    assert split_rows("layers.1.self_attn.out_proj.weight", width) == width
    assert split_rows("layers.1.mlp.shared_gate_up", 1024) == 512


def test_inference_rebuild(tmp_path):
    from benchmarks.report_dense_inference import report as inference

    for width in SHAPES:
        folder = tmp_path / f"d{width}"
        folder.mkdir()
        for name in ("adamw741.json", "inference.cold.json", "inference.timed.json"):
            (folder / name).symlink_to((ROOT / folder.name / name).resolve())
    inference(tmp_path)
    assert (tmp_path / "inference.csv").read_bytes() == (
        ROOT / "inference.csv"
    ).read_bytes()


def test_dense_attention_uses_future_key_and_gradient(monkeypatch):
    from types import SimpleNamespace

    import torch

    from benchmarks.situ_h128_front import _attention
    from benchmarks.tail_fast_rope import Pair

    x = torch.tensor([[[0.0], [2.0]]], requires_grad=True)
    qk = torch.zeros_like(x).unsqueeze(-1)

    def project(qkv, weights, cos, sin, rows):
        return qk, qk, qkv.view_as(qk)

    monkeypatch.setattr(Pair, "apply", project)
    a = SimpleNamespace(
        qk_norm=SimpleNamespace(
            q_weight=torch.ones(1), k_weight=torch.ones(1), eps=1e-6
        ),
        rope=SimpleNamespace(values=lambda n: (torch.ones(n), torch.zeros(n))),
        qkv_proj=lambda x: x,
        out_proj=lambda x: x,
        causal=False,
    )
    output = _attention(a, x)[0, 0, 0]
    assert output == 1
    output.backward()
    assert x.grad.tolist() == [[[0.5], [0.5]]]


def test_matched_loss_decomposition(tmp_path):
    import csv

    from benchmarks.report_masked_penalty import ROOT as goal_root
    from benchmarks.report_masked_penalty import report as penalty

    out = tmp_path / "penalty.csv"
    penalty(out)
    assert out.read_bytes() == (goal_root / "masked_penalty.csv").read_bytes()
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32
    for row in rows:
        assert float(row["native"]) == pytest.approx(
            float(row["common_mx"]) + float(row["readout"]), abs=1e-12
        )
