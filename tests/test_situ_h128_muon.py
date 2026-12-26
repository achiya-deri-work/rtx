"""Check full BF16 Muon for both physical layouts and publication policies."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.probe_situ_h128_muon import capture, fixture
from benchmarks.situ_h128_muon import Schedule, solve
from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon import NormalizeBF16
from rtx.kernels.expert_muon_apply import BF16Apply


def test_invalid_h128():
    with pytest.raises(ValueError):
        SymGram(rows=128)
    with pytest.raises(ValueError):
        SymGram(rows=128, width=256, poly=True, bf16=True)
    with pytest.raises(ValueError):
        BF16Apply(True, hidden=128, pair_mode="apply")
    with pytest.raises(ValueError):
        BF16Apply(False, hidden=128, width=700)
    with pytest.raises(ValueError):
        NormalizeBF16(123)


@gpu
@pytest.mark.parametrize("width", [512, 768, 1024])
@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("collect", [False, True])
def test_physical_muon(width, down, collect):
    with torch.cuda.stream(torch.cuda.Stream()):
        step, reset, state, grad, clip = fixture(width, down, collect)
        candidate = capture(step, Schedule(gram_k=32))
        reference = capture(step, None)
        gradients = grad.view(-1, width, 128) if down else grad.view(-1, 128, width)
        # Build a sequence with zeros, a repeated row and very small gradients.
        readings = []
        for graph in (reference, candidate):
            reset()
            gen = torch.Generator(device=grad.device).manual_seed(914)
            for scale in [1.0, 1e-11, 0.001]:
                clip.fill_(0.7 if scale == 1.0 else 1.0)
                gradients.normal_(std=scale, generator=gen)
                gradients[0].zero_()
                gradients[1].copy_(gradients[1, :1].clone().expand_as(gradients[1]))
                gradients[2].mul_(1e-11)
                graph.replay()
                if graph is reference:
                    readings.append([t.clone() for t in state])
                else:
                    for a, b in zip(state, readings.pop(0), strict=True):
                        assert torch.equal(a, b)
        if collect:
            assert torch.equal(state[3], state[1].view(-1, 128).abs().amax(1))
        assert torch.equal(state[1], state[0].bfloat16())
        assert torch.isfinite(state[0]).all()


@gpu
def test_guard_packed_bank():
    x = torch.empty(4, 128, 768, dtype=torch.bfloat16, device="cuda")
    model = x.view(2, 256, 768)
    for invalid in (model[0], x):
        with pytest.raises(ValueError):
            solve(
                x,
                invalid.float(),
                invalid,
                None,
                x.new_empty(2, dtype=torch.float32),
                schedule=Schedule(),
            )


def test_archive():
    from benchmarks.report_situ_h128_muon import ROOT, records

    rows = list(records(ROOT, ROOT.parent))
    assert len(rows) == 8
    assert {r["arm"] for r in rows} == {"mx", "batched", "publish"}
