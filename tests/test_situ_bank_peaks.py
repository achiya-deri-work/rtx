"""Preserve both SiTU branches and the stochastic backward with one shared pack."""

from dataclasses import replace

import pytest
import torch
from test_situ_published_grid import PLAN, SHAPE, gpu

from benchmarks.compare_situ_mx import inputs
from benchmarks.compare_situ_publish import summaries
from rtx.experimental_situ_eden import _peaks, _prepare, situ_eden
from rtx.experimental_situ_moe import SHARED_SCHEDULE
from rtx.experimental_situ_step import (
    _bank_peaks,
    _published_banks,
    _published_grid,
    _published_peaks,
    published_situ_experts,
)

DENSE = replace(
    SHARED_SCHEDULE,
    adjoint_path="paired_wide",
    pack_scales=True,
    joint_dy=True,
    joint_tile="64x64x256",
    down_dw_tile="64x64",
    gu_dw_tile="64x128",
)


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize(
    "shape", [SHAPE, (128, 1024, 4, 768, 128), (64, 4096, 8, 1024, 128)]
)
def test_meta_bank_shapes_and_gradients(share, shape):
    def matrix(*shape):
        return torch.empty(
            *shape, device="meta", dtype=torch.bfloat16, requires_grad=True
        )

    e, c, k, d, h = shape
    n = e * c // k
    x, g, w, sg, sd = (
        matrix(n, d),
        matrix(e, 2 * h, d),
        matrix(e, d, h),
        matrix(1024, d),
        matrix(d, 512),
    )
    v = torch.empty(e, c, device="meta", dtype=torch.float32, requires_grad=True)
    route = (
        torch.empty(e, c, device="meta", dtype=torch.int64),
        v,
        torch.empty(n, k, device="meta", dtype=torch.int64),
    )
    peaks = summaries((g, w))
    fn = (
        _published_banks
        if shape == SHAPE
        else torch.compile(
            _published_banks, fullgraph=True, dynamic=False, backend="aot_eager"
        )
    )
    out = fn(
        x,
        g,
        w,
        route,
        peaks,
        sg,
        sd,
        schedule=PLAN,
        shared_schedule=DENSE,
        graph_cast=True,
        share_codes=share,
    )
    assert out.shape == x.shape and out.dtype == x.dtype
    operands = x, g, w, sg, sd, v
    grads = torch.autograd.grad(out, operands, torch.empty_like(out))
    for p, grad in zip(operands, grads, strict=True):
        assert grad.shape == p.shape and grad.dtype == p.dtype
    with pytest.raises(ValueError, match="shared bank"):
        _bank_peaks(x, sg, sd[:256], *peaks, e, False)
    with pytest.raises(ValueError, match="native shared"):
        _published_banks(
            x,
            g,
            w,
            route,
            peaks,
            sg,
            sd,
            schedule=PLAN,
            shared_schedule=DENSE,
            share_codes=1,
        )


@gpu
@torch.no_grad()
@pytest.mark.parametrize(
    "shape", [SHAPE, (128, 128, 4, 768, 128), (64, 128, 8, 1024, 128)]
)
def test_scatter_fanout_and_factors(shape):
    (x, g, w, _), _, inv, _ = inputs(shape)
    d = x.shape[1]
    sg, sd = (
        torch.empty(*s, device=x.device, dtype=x.dtype) for s in ((1024, d), (d, 512))
    )
    for std in (0.0, 1e-22, 0.02, 1.0):
        for t, factor in zip((sg, sd, g, w, x), (0.1, 3, 0.2, 0.4, 1), strict=True):
            t.normal_(std=std * factor)
        x[::11] = 0
        x[1] *= 256
        peaks = summaries((g, w))
        for compiled in (False, True):
            r, f = _published_peaks(x, *peaks, len(g), compiled)
            a, b, c = _peaks(x, sg, sd, 0.5, compiled)
            both = _bank_peaks(x, sg, sd, *peaks, len(g), compiled)
            assert a.equal(r)
            torch.testing.assert_close(both, (r, b, f, c), rtol=0, atol=0)
            args = x, g, w, r, f, inv, 128, 128, len(g) == 128
            ref = [
                *_published_grid(*args),
                *_prepare(x, [c[:1], r], "linear_native_row"),
            ]
            got = _published_grid(*args, True)
            for actual, expected in zip(got, ref, strict=True):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@gpu
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize("early", [0,4])
def test_shared_training_exact(compiled, share, early):
    (x, g, w, v), ids, inv, dy = inputs(SHAPE)
    peaks = summaries((g, w))
    sg, sd = (
        torch.randn(*s, device=x.device, dtype=x.dtype).mul_(0.02).requires_grad_()
        for s in ((1024, 512), (512, 512))
    )

    def ref(x, g, w, v, sg, sd):
        routed = published_situ_experts(
            x, g, w, (ids, v, inv), peaks, schedule=PLAN, graph_cast=True
        )
        dense = situ_eden(x, sg, sd, schedule=DENSE, rotation_size=16)
        return (routed + dense.float()).bfloat16()

    def trial(x, g, w, v, sg, sd):
        return _published_banks(
            x,
            g,
            w,
            (ids, v, inv),
            peaks,
            sg,
            sd,
            schedule=PLAN,
            shared_schedule=DENSE,
            graph_cast=True,
            share_codes=share,
            early_quarters=early,
        )

    fns = (ref, trial)
    if compiled:
        fns = tuple(torch.compile(fn, fullgraph=True, dynamic=False) for fn in fns)
    for a in (x, -x * 3):
        tensors = a.detach().requires_grad_(), g, w, v, sg, sd
        results = []
        for fn in fns:
            torch.manual_seed(712)
            out = fn(*tensors)
            grads = torch.autograd.grad(out, tensors, dy.bfloat16())
            results.append((out, *grads, torch.cuda.get_rng_state()))
        torch.testing.assert_close(*results, atol=0, rtol=0)
