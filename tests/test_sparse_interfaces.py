"""Use a zero-block encoder to isolate the two ends and the masked prediction loss."""

import pytest
import torch
import torch.nn.functional as F

from benchmarks import train_sparse_mlm as mlm
from benchmarks.sparse_interfaces import ARMS, EMBED_RMS, supervised_batch


def encoder(monkeypatch, arm):
    monkeypatch.setattr(mlm, "DEPTH", 0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(841)
        return mlm.Encoder("silu", interface_study=arm, interface_seed=841)


def test_default_stack_uses_direct_lookup_and_tied_classifier(monkeypatch):
    monkeypatch.setattr(mlm, "DEPTH", 0)
    model = mlm.Encoder("silu", attention="mxfp8")
    assert set(dict(model.named_parameters())) == {"embed.weight", "norm.weight"}
    assert model.classifier_weight().data_ptr() == model.embed.weight.data_ptr()
    ids = torch.tensor([mlm.MASK, 23, 72, 23])
    x = model.embed(ids).bfloat16()
    assert torch.equal(model.token_inputs(ids), x)
    expected = F.linear(model.norm(x.float()).bfloat16(), model.embed.weight[:mlm.MASK].bfloat16())
    assert torch.equal(model(ids, None, None), expected.float())


@pytest.mark.parametrize("arm", ARMS)
def test_packed_loss_and_gradients(monkeypatch, arm):
    model = encoder(monkeypatch, arm)
    ids = torch.tensor([257, 23, 72, 257, 84, 257, 23, 23])
    labels = torch.tensor([10, 23, -100, 4, 44, -100, -100, -100])
    pos, cu = torch.arange(8), torch.tensor([0, 8], dtype=torch.int32)
    _, targets, _, index, _ = supervised_batch((ids, labels, pos, cu), 8)
    assert index[:4].tolist() == [0, 1, 3, 4]
    logits = model(ids, pos, cu)
    packed = model(ids, pos, cu, index)
    torch.testing.assert_close(logits[index], packed, rtol=0, atol=0)
    loss = F.cross_entropy(logits, labels)
    reduced = F.cross_entropy(packed, targets)
    torch.testing.assert_close(loss, reduced)
    g0 = torch.autograd.grad(loss, tuple(model.parameters()))
    g1 = torch.autograd.grad(reduced, tuple(model.parameters()))
    for a, b in zip(g0, g1, strict=True):
        # Removing zero rows changes the dW reduction order before BF16 rounding.
        assert (a.float() - b.float()).norm() <= 1e-4 * a.float().norm()
    assert all(p.grad is None for p in model.parameters())
    assert (model.classifier_weight().data_ptr() == model.embed.weight.data_ptr()) == (arm != "J")
    assert torch.equal(model.classifier_weight(), model.embed.weight[:257])
    assert abs(model.input_table().float().square().mean().sqrt().item() - EMBED_RMS) < .001
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            assert module.weight.dtype == torch.bfloat16 and module.bias is None


def test_matching_end_initialization(monkeypatch):
    both = encoder(monkeypatch, "I")
    for arm, end in (("G", "input_proj"), ("H", "output_proj")):
        single = encoder(monkeypatch, arm)
        assert torch.equal(single.embed.weight, both.embed.weight)
        for a, b in zip(getattr(single, end).parameters(), getattr(both, end).parameters(), strict=True):
            assert torch.equal(a, b)


def test_no_silent_target_truncation():
    with pytest.raises(ValueError, match="3 supervised"):
        supervised_batch((None, torch.tensor([0, 8, 2]), None, None), 2)


def test_probe_leaves_training_gradients_intact(monkeypatch):
    from benchmarks.sparse_interfaces import probe

    model = encoder(monkeypatch, "I")
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    before = [p.grad._version for p in model.parameters()]
    batch = (torch.tensor([257, 23, 72, 257]), torch.tensor([45, 23, -100, 84]),
             torch.arange(4), torch.tensor([0, 4], dtype=torch.int32))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda t: t)
    stats = probe(model, batch)
    assert len(stats["interface/singular_values"]) == 258
    assert -1 <= stats["interface/vocab_grad_cosine"] <= 1
    assert all((p.grad == 1).all() for p in model.parameters())
    assert [p.grad._version for p in model.parameters()] == before
