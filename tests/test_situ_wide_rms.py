"""Verify E128 NS5 direction, RMS, master update and both packed orientations."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_wide_rms as study
from benchmarks.situ_muon_pack import Finish, MuonWriter
from benchmarks.train_situ_muon_exact import normalized


@gpu
@pytest.mark.parametrize("gate", [True, False])
@torch.no_grad()
def test_wide_packed(gate):
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(721)
        shape = (128, 256, 768) if gate else (128, 768, 128)
        initial = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
        grad = torch.zeros_like(initial)
        rates = torch.tensor([1 - 3e-5, -3e-4 * 0.2 * 768**0.5], device="cuda")
        unit = rates.new_tensor([0.0, 1.0])
        clip = rates.new_tensor(0.375)
        w = MuonWriter(initial, gate, "loop", 128)
        expected = MuonWriter(initial, gate, "loop", 128)

        def step():
            study.packed(w, grad, rates, clip)
            study.launch(
                Finish(), grad.numel() // 1024, 1, w.peaks, w.outer, w.violation
            )

        step()
        w.master.copy_(initial)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            step()
        for magnitude in (0.0, 1e-11, 1.0, 0.03):
            grad.normal_(std=magnitude)
            grad[0].zero_()
            if gate:
                grad[:, 128:] *= 0.001
            graph.replay()
            look = torch.empty_like(grad)
            study.launch(
                study.FullMomentum(), grad.numel(), 1, expected.m, grad, clip, look
            )
            x = look.view(-1, 128, 768) if gate else look
            raw = torch.empty_like(grad)
            config = study.situ_h128_muon.Schedule(gram_k=32)
            mx = expected.master.clone()
            source = torch.empty_like(initial)
            study.solve(x.clone(), mx, source, None, rates, schedule=config)
            study.situ_h128_muon.solve(
                x, torch.zeros_like(mx), raw, None, unit, schedule=config
            )
            expected.master.mul_(rates[0]).add_(
                normalized(raw.view_as(x)).view_as(mx), alpha=-3e-4
            )
            expected.outer.copy_(expected.next * (1 / 768))
            rounded = expected.master.bfloat16()
            expected.next.copy_(rounded.abs().amax().float())
            expected.encode(rounded)
            assert torch.equal(mx, expected.master)
            assert torch.equal(source, rounded)
            assert not w.violation.item()
            for a, b in zip(
                (w.m, w.master, w.outer, w.next, *w.layouts),
                (
                    expected.m,
                    expected.master,
                    expected.outer,
                    expected.next,
                    *expected.layouts,
                ),
                strict=True,
            ):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_reject_wrong_width():
    x = torch.empty(1, 128, 512)
    with pytest.raises(ValueError, match="D768"):
        study.solve(x, x, x, None, x, schedule=study.situ_h128_muon.Schedule(gram_k=32))
