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
