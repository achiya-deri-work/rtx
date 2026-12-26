"""Numerical controls for isolated bidirectional normalization changes."""

import pytest
import torch

from benchmarks.masked_stabilization import attend, install_variant
from rtx.models import DecoderConfig, DecoderOnlyTransformer


def tiny_model():
    model = DecoderOnlyTransformer(
        DecoderConfig(
            vocab_size=258,
            max_seq_len=32,
            num_layers=1,
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=2,
            post_sublayer_norm=False,
        )
    )
    model.layers[0].self_attn.causal = False
    return model


@pytest.mark.parametrize("sink", [False, True])
def test_bidirectional_logits_and_adjoint(sink):
    torch.manual_seed(810)
    triple = [
        torch.randn(2, 3, 7, 8, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    ]
    q, k, v = triple
    y = attend(q, k, v, sink=sink)
    logits = (q @ k.mT) / 8**0.5
    p = logits.exp()
    ref = (p / (p.sum(-1, keepdim=True) + int(sink))) @ v
    torch.testing.assert_close(y, ref)
    grad = torch.randn_like(y)
    dx = torch.autograd.grad(y, triple, grad)
    gold = torch.autograd.grad(ref, triple, grad)
    torch.testing.assert_close(dx, gold)
    assert (
        torch.autograd.grad(attend(q, k, v, sink=sink)[:, :, 0].sum(), v)[0][
            :, :, -1
        ].min()
        > 0
    )


@pytest.mark.parametrize("kind", ["tanhnorm", "derf", "dyt"])
def test_two_prenorms_and_zero_input(kind):
    model = tiny_model()
    layer = model.layers[0]
    original = dict(model.named_parameters())
    install_variant(model, kind)
    assert all(dict(model.named_parameters())[k] is v for k, v in original.items())
    assert layer.self_attn.qk_norm is not None
    for norm in (layer.input_layernorm, layer.pre_feedforward_layernorm):
        x = torch.linspace(-4, 4, 128).repeat(3, 1)
        x[0].zero_()
        x[1].mul_(1e-7)
        x.requires_grad_()
        if kind == "tanhnorm":
            r = torch.linalg.vector_norm(x, dim=-1, keepdim=True) / 128**0.5
            ref = x * (torch.tanh(r) / r).nan_to_num(1.0)
        elif kind == "derf":
            ref = torch.erf(x * 0.5)
        else:
            ref = torch.tanh(x * 0.5)
        y = norm(x)
        torch.testing.assert_close(y, ref)
        y.sum().backward()
        assert torch.isfinite(x.grad).all()
        assert all(torch.isfinite(p.grad).all() for p in norm.parameters())
        if kind == "tanhnorm":
            torch.testing.assert_close(x.grad[0], torch.ones_like(x[0]))


def test_no_causal_interventions():
    model = tiny_model()
    model.layers[0].self_attn.causal = True
    with pytest.raises(ValueError, match="bidirectional"):
        install_variant(model, "sink")


def test_sink_keeps_qk_weights_and_rotary(monkeypatch):
    from benchmarks.tail_fast_rope import Pair
    from rtx.models.decoder import _apply_rope

    model = tiny_model()
    attn = model.layers[0].self_attn
    weights = attn.qk_norm
    install_variant(model, "sink")
    assert attn.qk_norm is weights

    def prologue(x, w, c, s, rows):
        assert torch.equal(w, torch.stack((weights.q_weight, weights.k_weight)))
        assert c.dtype == s.dtype == torch.float32 and rows == 8
        q, k, v = x.reshape(*x.shape[:2], 3, 2, 64).permute(2, 0, 3, 1, 4)
        q, k = weights(q, k)
        return tuple(
            t.transpose(1, 2) for t in (_apply_rope(q, c, s), _apply_rope(k, c, s), v)
        )

    monkeypatch.setattr(Pair, "apply", prologue)
    x = torch.randn(2, 16, 128, dtype=torch.bfloat16, requires_grad=True)
    y = attn(x)
    y[:, 0].float().sum().backward()
    assert x.grad[:, -1].abs().sum() > 0
    assert all(p.grad.abs().sum() > 0 for p in weights.parameters())


def test_interaction_is_distinct_from_improved_loss():
    from benchmarks.report_masked_stabilization import summarize

    rows = []
    times = []
    for seed in (1, 2):
        for mode in ("validation", "common_mx"):
            rows.append(
                {
                    "optimizer": "adamw",
                    "variant": "sink",
                    "seed": seed,
                    "step": 1500,
                    "mode": mode,
                    "mx_loss": 0.55,
                    "nv_loss": 0.56,
                    "mx_acc": 0.82,
                    "nv_acc": 0.81,
                    "mx_change": 0.05,
                    "nv_change": 0.04,
                    "nv_acc_change_pp": -1.0,
                    "rms_gap": 0.02,
                    "delta_loss": 0.01,
                    "interaction": -0.01,
                }
            )
        times.append(
            {
                "optimizer": "adamw",
                "variant": "sink",
                "seed": seed,
                **dict.fromkeys(
                    (
                        "ref_ktps",
                        "nv_ktps",
                        "paired",
                        "ref_peak_mib",
                        "nv_peak_mib",
                        "mx_clip_rate",
                        "publish_clip_rate",
                        "mx_max_grad",
                        "publish_max_grad",
                    ),
                    1.0,
                ),
            }
        )
    for row in summarize(rows, times):
        assert row["narrower"] == 2
        assert row["nv_better"] == 0
        assert row["interaction_sd"] == 0


def test_matched_stabilization_records(tmp_path):
    from pathlib import Path

    from benchmarks.report_masked_stabilization import report

    parent = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/masked_e32"
    root = parent / "stabilization"
    for source in root.glob("stab-*.json"):
        (tmp_path / source.name).symlink_to(source)
    report(tmp_path, control=parent / "per_sample", seeds=[741])
    report(tmp_path, control=parent / "per_sample", variants=["sink"])
    for prefix in ("", "sink_"):
        for name in ("updates.csv", "summary.csv", "curves.csv"):
            assert (tmp_path / (prefix + name)).read_bytes() == (
                root / (prefix + name)
            ).read_bytes()
