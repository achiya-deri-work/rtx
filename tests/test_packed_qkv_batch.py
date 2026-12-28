"""Grouped QKV writes preserve the full-batch projection gradient and gain reductions."""

import pytest
import torch

from rtx import _mxfp8_cute as mx
from rtx._mxfp8_cute_batch import _geometry, grouped_qkv
from rtx.autotune._cute_panels import candidates


def test_geometry():
    opts = {"hq": 16, "hk": 16, "batch": 50, "bound": 512}
    p = mx.native_plan(64, True, **opts)
    assert p.backward == 40 and p.inverse == 2
    assert mx.BWD[p.backward].stage_stats and mx.BWD[p.backward].compiler == 2
    assert mx.native_plan(64, True, hq=16, hk=16) in candidates(True, **opts)
    assert mx.native_plan(64, True, **(opts | {"batch": 49})).backward == 29
    assert mx.native_plan(64, True, **(opts | {"bound": 1024})).backward == 29
    x = torch.empty(51200, 48, 64, device="meta")
    cu = torch.empty(51, dtype=torch.int32, device="meta")
    assert _geometry(x, cu, 512, p) == 25600
    for v, b in ((x[:-1], p), (x, mx.CONTROL), (x, p._replace(backward=19))):
        with pytest.raises(ValueError):
            _geometry(v, cu, 512, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("groups", [1, 2])
def test_compiled_joint(groups):
    torch.manual_seed(304)
    n, h = 25600, 16
    cu = torch.arange(0, n + 1, 512, dtype=torch.int32, device="cuda")
    a = torch.randn(n, 32, device="cuda")
    sin, cos = a.sin(), a.cos()
    x = torch.randn(groups * n, 3 * h, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(2, 1, 64, device="cuda", requires_grad=True)
    g = torch.zeros(h, 1, 1, device="cuda", requires_grad=True)
    dy = torch.randn(groups * n, h, 64, device="cuda", dtype=torch.bfloat16)
    p = tuple(mx.native_plan(64, True, hq=h, hk=h, bound=512, batch=50))

    def joint(x, w, g):
        return grouped_qkv(x, w, g, sin, cos, cu, 512, 1e-5, p)

    compiled = torch.compile(joint, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def run():
        out = compiled(x, w, g)
        return out, *torch.autograd.grad(out, (x, w, g), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            got = run()
        for _ in range(2):
            with torch.no_grad():
                x.normal_()
                dy.normal_()
                w.uniform_(0.7, 1.3)
                g.uniform_(-0.4, 0.4)
            graph.replay()
            parts = [
                mx._apply(
                    *v.chunk(3, 1), cu, 512, 0, False, 1e-5, (2, 9, 2, 29, 1), None, 0, w, g, sin, cos
                )
                for v in x.split(n)
            ]
            ref = torch.cat(parts)
            assert torch.equal(got[0], ref)
            grads = torch.autograd.grad(ref, (x, w, g), dy)
            for z, r in zip(got[1:], grads, strict=True):
                assert z.isfinite().all() and r.isfinite().all()
                assert (z.float() - r.float()).norm() <= 0.0001 * r.float().norm()


def test_packed_bound_is_capacity_not_stride():
    plan = mx.native_plan(64, True, hq=16, hk=16, batch=100, bound=4608)
    x = torch.empty(51200, 48, 64, device="meta")
    cu = torch.empty(101, dtype=torch.int32, device="meta")
    assert _geometry(x, cu, 4608, plan, True) == len(x)
    with pytest.raises(ValueError, match="capacity"):
        _geometry(x, cu, 511, plan, True)
    with pytest.raises(ValueError):
        _geometry(x, cu, 4608, plan)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("plan", [(2, 9, 2, 29, 1), (2, 9, 4, 41, 6), (2, 9, 4, 42, 7), (2, 9, 4, 43, 6), (2, 9, 4, 44, 6)])
def test_changed_ragged_offsets_replay(plan):
    from rtx._mxfp8_cute_batch import packed_qkv

    torch.manual_seed(846)
    n = 4096
    cu = torch.arange(0, n + 1, 512, dtype=torch.int32, device="cuda")
    a = torch.randn(n, 32, device="cuda")
    sin, cos = a.sin(), a.cos()
    x = torch.randn(n, 48, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(2, 1, 64, device="cuda", requires_grad=True)
    g = torch.zeros(16, 1, 1, device="cuda", requires_grad=True)
    dy = torch.randn_like(x[:, :16])
    control = (2, 9, 2, 29, 1)

    def joint(x, w, g):
        return packed_qkv(x, w, g, sin, cos, cu, 1024, 1e-5, plan)

    compiled = torch.compile(joint, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def run():
        out = compiled(x, w, g)
        return out, *torch.autograd.grad(out, (x, w, g), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            got = run()
        for ends in ([0, 1024, 1024, 2048, 3072, 3073, 3104, 3105, 4096],
                     [0, 1, 499, 1523, 2222, 3000, 3555, 4096, 4096],
                     [0, 123, 699, 1617, 2222, 3200, 4096, 4096, 4096]):
            cu.copy_(cu.new_tensor(ends))
            with torch.no_grad():
                x.normal_()
                dy.normal_()
                w.uniform_(0.7, 1.3)
                g.uniform_(-0.4, 0.4)
            graph.replay()
            ref = mx._apply(*x.chunk(3, 1), cu, 1024, 0, False, 1e-5, control, None, 0, w, g, sin, cos)
            assert torch.equal(ref, got[0])
            for actual, expected in zip(got[1:], torch.autograd.grad(ref, (x, w, g), dy), strict=True):
                assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
                assert (actual.float() - expected.float()).norm() <= 1e-4 * expected.float().norm()


def test_stats_schedule_scope():
    opts = {"hq": 16, "hk": 16, "batch": 100, "bound": 1024}
    plans = candidates(True, **opts)
    assert plans[1] == mx.native_plan(64, **opts) == (2, 9, 4, 43, 6)
    assert plans[2] == (2, 9, 4, 41, 6)
    assert mx.BWD[43].local_pairs and mx.BWD[44].local_pairs
    assert mx.BWD[41].ragged_stats and mx.ROWS[6].interleave
    nearby = candidates(True, **(opts | {"batch": 97}))
    assert nearby[1].backward == 29 and nearby[2].backward == 41
    assert (2, 9, 4, 42, 7) in plans and (2, 9, 2, 29, 1) in plans
    for change in ({"bound": 1025}, {"cross": True}, {"causal": True}, {"mode": 1}, {"hk": 4}, {"d": 128}):
        assert all(p.backward not in (41, 42, 43, 44) for p in candidates(True, **(opts | change)))
