"""Compare optimizer graphs on fresh gradients, including the lagged scale."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.situ_adam_pack import RoutedWriter


@gpu
@pytest.mark.parametrize(
    "gate,panel", [(True, 0), (False, 0), (True, 128), (False, 128)]
)
def test_graph(gate, panel):
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(105)
        shape = (3, 256, 768) if gate else (3, 768, 128)
        w = torch.randn(shape, device="cuda").mul_(0.02).bfloat16()
        w[0, :32, :32] = 0
        w[1, :, 3] *= 10
        rates = torch.tensor([1.0, 3e-5, 0.001, 0.125], device="cuda")
        g = torch.randn_like(w)
        writers = [
            RoutedWriter(w, gate, s, panel) for s in ("separate", "staged", "fused")
        ]
        graphs = []
        for a in writers:
            a.step(g, rates)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                a.step(g, rates)
            graphs.append(graph)
        ref = writers[0]
        for t in range(5):
            g.normal_()
            rates[0] = 0.1 if t % 2 else 1.0
            expected = ref.master.bfloat16().abs().amax().float() * (1 / 768)
            for graph in graphs:
                graph.replay()
            assert ref.outer.item() == expected.item()
            assert torch.equal(ref.master.bfloat16(), ref.model)
            for a in writers[1:]:
                assert a.model is None
                assert torch.equal(a.master, ref.master)
                assert torch.equal(a.m, ref.m) and torch.equal(a.v, ref.v)
                assert torch.equal(a.next, ref.next) and torch.equal(a.outer, ref.outer)
                assert not a.violation.item()
                for left, right in zip(a.layouts, ref.layouts, strict=True):
                    torch.testing.assert_close(
                        left.view(torch.uint8), right.view(torch.uint8), rtol=0, atol=0
                    )
        for a, graph in zip(writers, graphs, strict=True):
            a.next.mul_(1e-4)
            graph.replay()
            assert a.violation.item()
            graph.replay()
            assert a.violation.item()


@gpu
def test_packed_backward_against_current_trainer():
    """Isolate bypassing BF16 leaves from the numerical effect of the lag."""
    from dataclasses import replace

    from torch._inductor import config

    from benchmarks.compare_situ_adam_pack import (
        TrainingSeeds,
        build,
        grid,
        pub,
        valid,
    )

    with torch.cuda.stream(torch.cuda.Stream()):
        shape, base, mx = grid.registered(3)
        plan = replace(
            base,
            gate="fma",
            joint_scatter=True,
            wide_down=True,
            adjoint="paired_stream",
        )
        work = pub.inputs(shape)
        ref = pub.oracle(*work)
        runs = []
        for mode in ("dynamic", "current"):
            seeds = TrainingSeeds(("routed",), share_gradient=False)
            with config.patch(post_grad_custom_pre_pass=seeds, fx_graph_cache=False):
                run = build(mode, {"nv": plan, "mx": mx}, work, ref)
            assert seeds.counts["routed"] == 1
            run.opt.restore(work[0][1:3])
            runs.append(run)
        old, packed = runs
        for seed in (919, 920, 921):
            torch.manual_seed(seed)
            with torch.no_grad():
                work[0][0].normal_()
                work[-1].normal_(std=0.01)
                work[1].add_(1).remainder_(len(work[0][0]))
                work[2].copy_(work[2].roll(1, 0))
            states = []
            for run in runs:
                torch.manual_seed(seed)
                run.replay()
                valid(run)
                states.append(torch.cuda.get_rng_state())
            assert torch.equal(*states)
            for a, b in zip(old.values[:5], packed.values[:5], strict=True):
                assert torch.equal(a, b)
            assert torch.equal(old.norm, packed.norm)
            for i, bank in enumerate(packed.opt.banks):
                assert torch.equal(old.opt.masters[i], bank.master)
                assert torch.equal(old.opt.first[i], bank.m)
                assert torch.equal(old.opt.second[i], bank.v)
