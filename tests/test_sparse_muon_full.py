"""Full-width expert Muon must preserve every logical matrix."""

import pytest
import torch

from benchmarks.g2detr_grouped_muon import _batched_zeropower
from benchmarks.sparse_muon import A, B, C
from benchmarks.sparse_muon_lt import FullSolver
from benchmarks.sparse_muon_study import MUON
from rtx.kernels.expert_muon import FullMomentum, FullPublish
from rtx.kernels.mxfp8_saved import launch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)


@pytest.mark.parametrize("shape", [(120, 256, 768), (60, 768, 256)])
@torch.no_grad()
def test_full_muon_replay(shape):
    torch.manual_seed(842)
    with torch.cuda.stream(torch.cuda.Stream()):
        device = torch.device("cuda", torch.cuda.current_device())
        solver = FullSolver(device)
        w = torch.randn(shape, device=device) * 0.02
        m = torch.zeros_like(w)
        g = torch.empty_like(w, dtype=torch.bfloat16)
        clip, rates = w.new_tensor(1.0), w.new_tensor([1.0, 0.0])
        model = torch.empty_like(g)
        peaks = g.new_empty(w.numel() // 128)
        reference = torch.nn.Parameter(w[1].clone())
        opt = torch.optim.Muon([reference], lr=0.00035, **MUON)

        def update():
            x = torch.empty_like(g)
            launch(FullMomentum(), w.numel(), 1, m, g, clip, x)
            delta = solver(x)
            launch(FullPublish(), w.numel(), 1, w, delta, model, peaks, rates)
            return delta

        g.zero_()
        update()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = update()
        mean = torch.zeros_like(w)
        for scale, lr in [(1.0, 0.00035), (0.37, 0.00012), (1.0, 0.000035)]:
            g.normal_()
            g[0].zero_()
            g[2].mul_(1e-11)
            g[3].copy_(g[3, :1].clone().expand_as(g[3]))
            clip.fill_(scale)
            rates[0].fill_(1 - lr * 0.1)
            rates[1].fill_(-lr * (0.2 * 768**0.5))
            grad = g.float() * scale
            mean.lerp_(grad, 0.05)
            direction = grad.lerp(mean, 0.95)
            expected = _batched_zeropower(direction, (A, B, C), 5, 1e-7)
            old = w.clone()
            graph.replay()
            assert torch.equal(mean, m)
            assert torch.isfinite(result).all()
            assert not result[0].count_nonzero()
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            target = old.mul(1 - lr * 0.1).add_(expected, alpha=-lr * (0.2 * 768**0.5))
            assert torch.equal(target, w)
            assert torch.equal(model, w.bfloat16())
            assert torch.equal(peaks, model.view(-1, 128).abs().amax(1))
            # Compare against a real singleton Muon call with identical
            # input and history. Default addmm can round differently.
            reference.copy_(old[1])
            reference.grad = grad[1]
            opt.param_groups[0]["lr"] = lr
            opt.step()
            assert torch.equal(opt.state[reference]["momentum_buffer"], m[1])
            assert (w[1] - reference).norm() < 0.04 * (reference - old[1]).norm()
        for invalid in (g[:1], g.mT, m, g[:, :, 1:]):
            with pytest.raises(ValueError, match="operand"):
                solver(invalid)
