"""Audit normalization and the virtual projection split without CUDA."""

import pytest
import torch
from torch import nn

from benchmarks.train_eden_projection import HiddenMuon, Prenorm, SinkAttention
from rtx.models.decoder import (
    CausalSelfAttention,
    DecoderConfig,
    FP32RMSNorm,
    _apply_rope,
)


@pytest.mark.parametrize("mode", ["tanhnorm", "derf", "dyt", "affine"])
def test_prenorm(mode):
    src = FP32RMSNorm(128)
    op = Prenorm(src, mode)
    x = torch.randn(7, 128)
    x[0].zero_()
    x[1] *= 100
    x.requires_grad_()
    y = op(x)
    r = torch.linalg.vector_norm(x.double(), dim=-1, keepdim=True) / 128**0.5
    expected = {
        "tanhnorm": x * torch.where(r == 0, 1, torch.tanh(r) / r),
        "derf": torch.erf(0.5 * x),
        "dyt": torch.tanh(0.5 * x),
        "affine": x,
    }[mode]
    torch.testing.assert_close(y, expected.float())
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    if mode == "tanhnorm":
        assert torch.equal(x.grad[0], torch.ones_like(x[0]))


def test_causal_sink():
    cfg = DecoderConfig(
        vocab_size=257,
        hidden_size=128,
        num_attention_heads=2,
        num_layers=1,
        intermediate_size=256,
        max_seq_len=16,
        dtype=torch.float32,
    )
    a = CausalSelfAttention(cfg, layer_depth=1, device="cpu")
    a.reset_parameters()
    x = torch.randn(2, 16, 128, requires_grad=True)
    q, k, v = a.qkv_proj(x).view(2, 16, 3, 2, 64).permute(2, 0, 3, 1, 4).unbind()
    q, k = a.qk_norm(q, k)
    c, s = a.rope.values(16)
    q, k = _apply_rope(q, c, s), _apply_rope(k, c, s)
    logits = (q @ k.mT / 8).masked_fill(
        torch.ones(16, 16, dtype=torch.bool).triu(1), -torch.inf
    )
    scores = nn.functional.pad(logits, (0, 1)).softmax(-1)[..., :-1]
    want = a.out_proj((scores @ v).transpose(1, 2).reshape_as(x))
    y = SinkAttention(a)(x)
    torch.testing.assert_close(y, want)
    for actual, expected in zip(
        torch.autograd.grad(y.sum(), (x, *a.parameters())),
        torch.autograd.grad(want.sum(), (x, *a.parameters())),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_muon_split():
    model = nn.Module()
    model.layers = nn.ModuleDict(
        {
            "qkv_proj": nn.Linear(8, 24, bias=False),
            "gate_up_proj": nn.Linear(8, 32, bias=False),
            "down_proj": nn.Linear(16, 8, bias=False),
        }
    )
    model.embed = nn.Embedding(4, 8)
    params = list(model.parameters())
    trainer = HiddenMuon(model, params)
    assert [len(parts) for _, parts in trainer.slices] == [3, 2, 1]
    assert trainer.adam.param_groups[0]["params"][0] is model.embed.weight
    for master, parts in trainer.slices:
        assert torch.equal(master, torch.cat(parts))
        for p in parts:
            assert p.untyped_storage().data_ptr() == master.untyped_storage().data_ptr()
