"""Require exact master, momentum, delayed maximum and both Muon operands."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.situ_muon_pack import MuonWriter


@gpu
@pytest.mark.parametrize(
    "gate,width,panel",
    [(True, 768, 0), (False, 768, 384), (True, 1024, 128), (False, 1024, 0)],
)
def test_muon_bank(gate, width, panel):
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(178)
        w = (
            torch.randn(
                (3, 256, width) if gate else (3, width, 128),
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.02
        )
        w[0, :, :16] = 0
        w[1, 1, :] *= 8
        grad = torch.randn_like(w)
        rates = torch.tensor([0.99997, -0.0017], device="cuda")
        clip = rates.new_tensor(0.3)
        writers = [
            MuonWriter(w, gate, mode, panel)
            for mode in ("separate", "loop", "double", "full")
        ]
        graphs = []
        for bank in writers:
            bank.step(grad, rates, clip)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                bank.step(grad, rates, clip)
            graphs.append(graph)
        ref = writers[0]
        for i in range(5):
            grad.normal_()
            clip.fill_(0.125 * (i + 1))
            rates[1] *= 0.9
            expected = ref.master.bfloat16().abs().amax().float() * (1 / 768)
            for graph in graphs:
                graph.replay()
            assert ref.outer.item() == expected.item()
            assert torch.equal(ref.master.bfloat16(), ref.model)
            assert not ref.violation.item()
            for bank in writers[1:]:
                assert bank.model is None
                assert torch.equal(bank.master, ref.master)
                assert torch.equal(bank.m, ref.m)
                assert torch.equal(bank.outer, ref.outer)
                assert torch.equal(bank.next, ref.next)
                assert not bank.violation.item()
                for a, b in zip(bank.layouts, ref.layouts, strict=True):
                    torch.testing.assert_close(
                        a.view(torch.uint8), b.view(torch.uint8), rtol=0, atol=0
                    )
        for bank, graph in zip(writers, graphs, strict=True):
            bank.next.mul_(0.01)
            graph.replay()
            assert bank.violation.item()
            graph.replay()
            assert bank.violation.item()
