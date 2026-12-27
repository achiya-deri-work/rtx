"""Optimizer coverage, tied interfaces and logical matrix independence."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import benchmarks.sparse_muon_study as study
from benchmarks.sparse_update import FusedTrainer
from benchmarks.train_sparse_mlm import D, Encoder, IdentityProjection


@pytest.mark.parametrize("arm", list("ABCDE"))
def test_study_partition(arm):
    args = SimpleNamespace(
        arm="swiglu", attention="mxfp8", qkv="vector", warp_norm=True,
        execution="wide", outer_scales="hybrid", keep_eval_checkpoints=True,
        eval_every=500, save_every=500, log_every=50, optimizer_study=arm,
        expert_optimizer="adamw" if arm in "AD" else "full_split",
    )
    cfg = {}
    trainer = study.configure(args, cfg)
    assert cfg["muon_matrices"] == dict(A=0, B=1440, C=1472, D=0, E=1472)[arm]
    if arm in "AD":
        assert trainer is FusedTrainer
    else:
        assert trainer.func is (study.FullTrainer if arm == "B" else study.ResidualTrainer)
        assert trainer.keywords["split"]
    with torch.device("meta"):
        model = Encoder("silu", attention="mxfp8", dense_interfaces=arm in "DE")
        weights = study.attention_masters(model, [(p, p) for p in model.parameters()])
    expected = [t for b in model.blocks for t in (b.qkv.weight, b.out.weight)]
    assert list(map(id, weights)) == list(map(id, expected))
    assert sum(p.numel() for p in weights) == 32 * D**2
    assert sum(p.numel() for p in model.parameters()) == 302625040 + (arm in "DE") * 2 * D**2


def test_interface_identity_does_not_advance_rng():
    x = torch.randn(4, D, dtype=torch.bfloat16)
    state = torch.get_rng_state()
    a, b = IdentityProjection(), IdentityProjection()
    assert torch.equal(state, torch.get_rng_state())
    assert a.weight is not b.weight
    assert torch.equal(b(a(x)), x)


@torch.no_grad()
def test_batched_step_matches_independent_torch_muon(monkeypatch):
    d = 32
    monkeypatch.setattr(study, "D", d)
    monkeypatch.setattr(study, "DEPTH", 2)
    trainer = study.ResidualTrainer.__new__(study.ResidualTrainer)
    trainer.opt = SimpleNamespace(step=lambda: None)
    trainer.attention_ema = torch.zeros(8, d, d)
    trainer.attention = [nn.Parameter(torch.zeros(rows, d)) for rows in (3*d, d)*2]
    params = [nn.Parameter(torch.zeros(d, d)) for _ in range(8)]
    opt = torch.optim.Muon(params, lr=0.01, **study.MUON)
    rng = torch.Generator().manual_seed(417)
    for lr in (0.01, 0.003, 0.001):
        grads = torch.randn(8, d, d, generator=rng)
        grads.mul_(torch.arange(8)[:, None, None])
        for p, g in zip(params, grads, strict=True):
            p.grad = g
        opt.param_groups[0]["lr"] = lr
        opt.step()
        trainer.rates = torch.tensor([1 - lr * 0.1, -lr * 0.2 * d**0.5])
        for w, g in zip(trainer.attention, grads.flatten(0, 1).split([3*d, d]*2), strict=True):
            w.grad = g
        trainer.step_dense()
        torch.testing.assert_close(trainer.attention_ema, torch.stack(
            [opt.state[p]["momentum_buffer"] for p in params]
        ))
        torch.testing.assert_close(torch.cat(trainer.attention), torch.cat(params),
                                   atol=1e-7, rtol=1e-5)


def test_report_rejects_mismatched_streams(tmp_path):
    import json

    from benchmarks.sparse_optimizer_report import CONTROLS, load

    for arm in "AD":
        root = tmp_path / f"{arm}-842/swiglu"
        root.mkdir(parents=True)
        config = dict.fromkeys(CONTROLS, 123)
        config.update(seed=842, optimizer_study=arm, dense_interfaces=arm == "D")
        (root / "config.json").write_text(json.dumps(config))
        points = [{"step": 0, "val/loss": 5.0}, {"step": 500, "stream": arm}]
        (root / "metrics.jsonl").write_text("".join(json.dumps(p) + "\n" for p in points))
    with pytest.raises(ValueError, match="Unmatched controls"):
        load(tmp_path)
    points[-1]["stream"] = "A"
    (root / "metrics.jsonl").write_text("".join(json.dumps(p) + "\n" for p in points))
    assert set(load(tmp_path)[842]) == set("AD")
