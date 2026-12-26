"""Logical matrix boundaries, actual update parity and diagnostic branch selection."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import probe_projection_updates as probe
from benchmarks import projection_ns_study as ablation


def toy():
    torch.manual_seed(173)
    named = [("embed_tokens.weight", torch.randn(17, 8))]
    for i in range(6):
        for key, shape in [
            ("self_attn.qkv_proj", (24, 8)),
            ("self_attn.out_proj", (8, 8)),
            ("mlp.source.gate_up_proj", (32, 8)),
            ("mlp.source.down_proj", (8, 16)),
        ]:
            named.append((f"layers.{i}.{key}.weight", torch.randn(shape)))
    for _, p in named:
        p.grad = torch.randn_like(p)
    return SimpleNamespace(
        named_parameters=lambda: iter(named), parameters=lambda: (p for _, p in named)
    )


def test_only_projection_depth_changes():
    model = toy()
    standard = [p.detach().clone().requires_grad_() for p in model.parameters()]
    changed = [p.detach().clone().requires_grad_() for p in model.parameters()]
    old = probe.study.train.HiddenMuon(model, standard)
    new = ablation.ProjectionMuon(model, changed)
    for a, b, w in zip(standard, changed, model.parameters(), strict=True):
        a.grad = w.grad.clone()
        b.grad = w.grad.clone()
    old.step()
    new.step()
    for (name, _), a, b in zip(
        model.named_parameters(), standard, changed, strict=True
    ):
        assert torch.equal(a, b) == ("self_attn" not in name)
    assert [len(s) for _, s in new.slices] == [3, 1, 2, 1] * 6
    assert [g["ns_steps"] for g in new.muon.param_groups] == [3, 5] * 6


def test_momentum_and_master_delta():
    model = toy()
    masters = [p.clone().requires_grad_() for p in model.parameters()]
    opt = probe.study.train.HiddenMuon(model, masters)
    for w in masters:
        w.grad = torch.randn_like(w)
    opt.step()
    state = {
        "masters": [w.detach().clone() for w in masters],
        "muon": opt.muon.state_dict(),
        "adam": opt.adam.state_dict(),
        "names": [name for name, _ in model.named_parameters()],
    }
    result, norm = probe.update(model, state)
    assert len(result) == 42 and norm > 1
    for w, p in zip(masters, model.parameters(), strict=True):
        w.grad = p.grad.clone()
    probe._clip_masters(masters, 1.0)
    opt.step()
    for i in range(6):
        for j, roles in enumerate((("q", "k", "v"), ("o",), ("gate", "up"), ("down",))):
            k = 1 + 4 * i + j
            expected = masters[k].detach() - state["masters"][k]
            got = torch.cat([result[i, r]["master"] for r in roles])
            assert torch.equal(got, expected)


@pytest.mark.parametrize("bits", probe.ARMS)
def test_crossed_rule(bits):
    # Separate scalar Jacobians make every derivative choice observable.
    x, w = torch.tensor(2.0, requires_grad=True), torch.tensor(3.0, requires_grad=True)
    a, b, c = map(int, bits)
    ops = (lambda x, w: x * w, lambda x, w: 2 * x * w)
    y = probe.split_vjp(ops[a], ops[1 - a], (x, w), a != b, a != c)
    dx, dw = torch.autograd.grad(y, (x, w))
    assert y.item() == 6 * (1 + a)
    assert dx.item() == 3 * (1 + b)
    assert dw.item() == 2 * (1 + c)
