"""Check exact outgoing gradients in the first-block intervention."""

import pytest
import torch

from benchmarks import report_tail_first_dw as report
from benchmarks import tail_first_dw as f


def test_paired_contrasts():
    # A positive difference means higher loss or higher accuracy, as applicable.
    assert report.contrasts({"all_mx": 10, "nv": 14, "mx": 11, "bf16": 15}) == {
        "bf16_minus_nv": 1,
        "mx_minus_nv": -3,
        "bf16_minus_mx": 4,
        "nv_gap": 4,
        "mx_gap": 1,
        "bf16_gap": 5,
    }


def test_intervention_audit(monkeypatch):
    monkeypatch.setattr(f.study, "match", lambda run, ref: None)
    monkeypatch.setattr(f, "source", lambda: "verified")
    ref = {
        "source": "baseline",
        "name": "pre",
        "rng": "original",
        "init": "start",
        "final": "control",
        "records": [{"step": step} for step in range(0, 3001, 100)],
    }
    trial = dict(ref, worker="verified", first_dw="mx", final="changed")
    f.validate(trial, ref, "mx")
    for change in (
        {"rng": "shifted"},
        {"worker": "stale"},
        {"first_dw": "bf16"},
        {"final": "control"},
        {"records": trial["records"][:-1]},
    ):
        with pytest.raises(ValueError):
            f.validate({**trial, **change}, ref, "mx")


def test_scope():
    for mode in f.MODES:
        model = f.study.build("pre", 16, 713, device="meta")
        weight = model.layers[0].self_attn.qkv_proj.weight
        f.apply(model, mode)
        assert weight is model.layers[0].self_attn.qkv_proj.weight
        for i, l in enumerate(model.layers):
            a = l.self_attn
            assert isinstance(a.qkv_proj, f.FirstQKV) == (i == 0)
            assert type(a.out_proj) is f.job.tail.Linear
            assert a.out_proj.precision == l.mlp.precision == "nv"
            if i:
                assert a.qkv_proj.precision == "nv"
        f.study.common(model, True)
        assert model.layers[0].self_attn.qkv_proj.common


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_backward_products():
    old = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        layer = f.study.build("pre", 1, 713).layers[0].self_attn.qkv_proj
        x = torch.randn(
            (8, 512, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        dy = torch.randn((8, 512, 1536), device="cuda", dtype=torch.bfloat16) * 1e-3
        w = layer.weight
        before = torch.cuda.get_rng_state()

        def step(m):
            torch.cuda.set_rng_state(before)
            y = m(x)
            dx, dw = torch.autograd.grad(y, (x, w), dy)
            return y.detach(), dx, dw, torch.cuda.get_rng_state()

        y, dx, dw, after = step(layer)
        for mode in f.MODES:
            trial = f.FirstQKV(layer, mode)
            out, a, b, rng = step(trial)
            assert y.equal(out) and rng.equal(after) and a.equal(dx)
            _, ref = f.h.vjp.vjp(mode, x, w, dy)
            assert torch.isfinite(b).all() and not dw.equal(b)
            assert b.equal(ref)
            trial.common = True
            assert trial(x).equal(torch.nn.functional.linear(x, w))
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old
