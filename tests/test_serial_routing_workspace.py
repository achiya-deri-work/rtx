"""Graph-pool sharing requires a serial owner. Keep independent streams disjoint."""

from dataclasses import replace

import pytest
import torch

from rtx.routing_workspace import _current, serial_routing_workspace

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_serial_workspace_scope():
    assert _current.get() is None
    with serial_routing_workspace():
        outer = _current.get()
        with serial_routing_workspace():
            assert _current.get().key is not outer.key
        assert _current.get() is outer
    assert _current.get() is None


@cuda
def test_scoped_replay_and_private_state():
    from rtx._routing_hard import _get_plan

    torch.manual_seed(222)
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    data = [torch.rand(512, 32, device="cuda") for _ in range(4)]
    for stream in [a, b]:
        stream.wait_stream(torch.cuda.current_stream())

    def plan(i):
        return _get_plan(data[i], 4, 5, 96, True, 100 + i, qb_backend="native_warp")

    with serial_routing_workspace(), torch.cuda.stream(a):
        p, q = plan(0), plan(1)
        assert plan(0) is p
        assert p.tie is q.tie and p.token is q.token
        for key in ("loads", "phase", "current", "scores"):
            assert getattr(p, key).data_ptr() != getattr(q, key).data_ptr()
        assert p.initializer_graph.pool() == q.initializer_graph.pool()
        assert p.body_graph.pool() == q.body_graph.pool()
        assert p.initializer_graph.pool() != p.body_graph.pool()
        with torch.cuda.stream(b):
            other = plan(0)
            assert other.tie is not p.tie
            assert other.initializer_graph.pool() != p.initializer_graph.pool()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=a):
            pair = [p(data[0]), q(data[1])]
    with torch.cuda.stream(a):
        private = plan(0)
        assert private is not p and private.tie is not p.tie
        for i in range(3):
            data[0].uniform_()
            data[1].uniform_()
            g.replay()
            with torch.cuda.stream(b):
                independent = other(data[2])
            for j in [0, 1]:
                assert torch.equal(pair[j], private(data[j]))
            a.wait_stream(b)
            assert torch.equal(independent, private(data[2]))
        g.reset()
    a.synchronize()


@cuda
def test_late_stage_after_sixteen_rounds():
    from rtx._routing_hard import HardRoutingPlan

    torch.manual_seed(76)
    x = torch.rand(512, 32, device="cuda")

    def delay(scores, tie, current, loads, phase, token):
        # Leave the proposals unchanged until the real late body takes over.
        return current.clone(), loads.clone(), phase + 1

    base = HardRoutingPlan(x, 4, 5, 96, qb_backend="native_warp")
    assert base.early_op is not None
    stages = replace(base.stages, early=delay)
    with serial_routing_workspace():
        plans = [
            HardRoutingPlan(x, 4, 5, 96, qb_backend="native_warp", stages=stages, workspace=_current.get())
            for _ in range(2)
        ]
        for p in plans * 2:
            x.uniform_()
            got = p(x).clone()
            turns = int(p.phase)
            assert turns > 16
            # Replay the same steps eagerly, outside the shared graph pools.
            p.scores.copy_(x)
            p.initialize()
            for i in range(turns):
                p.body(p.early_op if i < 16 else None)
            assert bool((p.loads == p.n * p.k // p.e).all())
            assert torch.equal(got, p.current)
