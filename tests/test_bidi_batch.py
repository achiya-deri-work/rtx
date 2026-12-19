"""Checks on accumulation and checkpoint isolation for the batch-size study."""

import copy

import torch

from benchmarks.study_bidi_batch import Replay, combine, flatten


def test_target_weighting():
    x = torch.randn(23, 12)
    g = combine((5, {"x": x[:5].mean(0)}), (18, {"x": x[5:].mean(0)}))
    assert g[0] == 23
    torch.testing.assert_close(g[1]["x"], x.mean(0))


def test_one_step_reset():
    torch.manual_seed(137)
    model = torch.nn.Linear(12, 4)
    opt = torch.optim.AdamW(
        [{"params": [model.weight], "weight_decay": 0.1}, {"params": [model.bias], "weight_decay": 0.0}],
        lr=0.00004,
        betas=(0.9, 0.95),
        fused=True,
    )
    model(torch.randn(35, 12)).square().mean().backward()
    opt.step()
    probe = copy.deepcopy(model)
    replay = Replay(probe, copy.deepcopy(opt.state_dict()))
    opt.zero_grad(set_to_none=True)
    model(torch.randn(35, 12)).sum().backward()
    g = flatten(p.grad for p in model.parameters())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    before = flatten(model.parameters()).detach()
    opt.step()
    expected = flatten(model.parameters()).detach() - before
    for _ in range(2):
        replay.step(torch.randn_like(g))
        step, measured = replay.step(g)
        torch.testing.assert_close(measured, norm)
        torch.testing.assert_close(step, expected, atol=0, rtol=0)
        torch.testing.assert_close(flatten(probe.parameters()), before, atol=0, rtol=0)
