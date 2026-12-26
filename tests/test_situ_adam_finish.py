"""Check scale history, updated master and moments across changing graph inputs."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.situ_adam_finish import RoutedWriter, Writer


@gpu
@pytest.mark.parametrize(
    "gate,width,panel",
    [(True, 512, 0), (False, 512, 0), (True, 1024, 0), (False, 1024, 512)],
)
def test_finish(gate, width, panel):
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(116)
        shape = (3, 256, width) if gate else (3, width, 128)
        w = torch.randn(shape, device="cuda").mul_(0.02).bfloat16()
        w[0].zero_()
        w[1, :, 0] *= 100
        grad = torch.randn_like(w)
        rates = torch.tensor([0.7, 3e-5, 0.001, 0.2], device="cuda")
        a, b = [cls(w, gate, "staged", panel) for cls in (RoutedWriter, Writer)]
        graphs = []
        for bank in (a, b):
            bank.step(grad, rates)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                bank.step(grad, rates)
            graphs.append(graph)
        for i in range(5):
            if i == 3:
                for bank in (a, b):
                    bank.next.mul_(0.01)
            grad.normal_()
            rates[0].mul_(0.85)
            for graph in graphs:
                graph.replay()
            assert a.violation.item() == b.violation.item() == (i >= 3)
            for name in ("master", "m", "v", "next", "outer"):
                assert torch.equal(getattr(a, name), getattr(b, name))
            for x, y in zip(a.layouts, b.layouts, strict=True):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
