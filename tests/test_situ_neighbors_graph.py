"""Trace the intervention with real operator schemas without claiming CUDA speed."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from benchmarks.situ_h128_rotary import DirectPair
from benchmarks.situ_neighbors import OutputProjection
from benchmarks.train_situ_neighbors import NeighborGraph
from rtx import experimental_direct_projection as direct


@pytest.mark.parametrize("candidate", [True, False])
def test_intervention_fx(candidate):
    def trace(x, qkv, aff, c, s, o, w, upstream):
        plan = ((16384, "k256_full_n", candidate), "k256", "plain", "dw_first", 2)
        result = DirectPair.apply(x, qkv, aff, c, s, plan)
        cls = OutputProjection if candidate else direct._Direct
        y = cls.apply(o, w, False, "k256_full_n", "plain", "64x128", "dw_first")
        grad = torch.autograd.grad(
            (*result, y),
            (x, qkv, aff, o, w),
            (*[upstream.view_as(t) for t in result], upstream),
        )
        return (*result, y, *grad)

    def bf(*shape):
        return torch.empty(
            *shape, device="meta", dtype=torch.bfloat16, requires_grad=True
        )

    tables = [torch.empty(512, 32, device="meta") for _ in range(2)]
    gm = make_fx(trace, tracing_mode="fake")(
        bf(32768, 768),
        bf(2304, 768),
        bf(2, 64),
        *tables,
        bf(32768, 768),
        bf(768, 768),
        bf(32768, 768).detach(),
    )
    scan = NeighborGraph()
    scan(gm.graph)
    assert scan.counts["qkv_neighbors"] == scan.counts["o_neighbors"] == int(candidate)
    ops = [str(n.target) for n in gm.graph.nodes]
    assert ops.count("rtx_experimental.h128_rotary_axes.default") == 1
    assert ops.count("rtx_experimental.direct_axes.default") == 1
    assert ops.count("aten.rand.default") == 2


def test_candidate_joint_fullgraph_meta():
    def f(x, w, a, c, s, o, wo):
        q, k, v = DirectPair.apply(
            x,
            w,
            a,
            c,
            s,
            ((16384, "k256_full_n", True), "k256", "plain", "dw_first", 2),
        )
        z = OutputProjection.apply(
            o, wo, False, "k256_full_n", "plain", "64x128", "dw_first"
        )
        return q, k, v, z

    def bf(*shape):
        return torch.empty(
            *shape, device="meta", dtype=torch.bfloat16, requires_grad=True
        )

    c, s = (torch.empty(512, 32, device="meta") for _ in range(2))
    x, w, a, o, wo = (
        bf(32768, 768),
        bf(2304, 768),
        bf(2, 64),
        bf(32768, 768),
        bf(768, 768),
    )
    result = torch.compile(f, backend="aot_eager", fullgraph=True, dynamic=False)(
        x, w, a, c, s, o, wo
    )
    leaves = (x, w, a, o, wo)
    grads = torch.autograd.grad(result, leaves, [torch.empty_like(t) for t in result])
    for t, dt in zip(leaves, grads, strict=True):
        assert t.shape == dt.shape and t.dtype == dt.dtype
