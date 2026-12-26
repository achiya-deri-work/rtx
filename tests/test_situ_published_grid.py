"""One-grid H128 preparation with current BF16 model summaries."""

from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_situ_mx import inputs
from benchmarks.compare_situ_publish import summaries
from benchmarks.compare_situ_step import dynamic
from rtx.experimental_situ_moe import SiTUExpertSchedule, _overlap_square
from rtx.experimental_situ_step import (
    _published_grid,
    _published_peaks,
    published_situ_experts,
)

SHAPE = (8, 128, 4, 512, 128)
PLAN = SiTUExpertSchedule(
    gate="fma",
    adjoint="paired_stream",
    x_tile="64x64x256",
    z_tile="64x32x128",
    dy_tile="64x64x256",
    pack_scales=True,
    scatter_input=True,
    weights_first=True,
    grouped_scales=True,
    scatter_dy=True,
    joint_scatter=True,
    overlap_scan="down_stream",
    down_panel=256,
    wide_down=True,
    dx_panel=256,
    down_peaks=True,
    packed_gather=True,
)


@gpu
@torch.no_grad()
@pytest.mark.parametrize("reverse", [False, True])
def test_packed_layouts(reverse):
    (x, g, w, _), _, inv, _ = inputs(SHAPE)
    # Only weights may be offset. The peak scan needs an aligned X.
    g = torch.empty(g.numel() + 1, device=g.device, dtype=g.dtype)[1:].view_as(g)
    for std in (0.02, 0.0, 1e-23, 0.1):
        g.normal_(std=std)
        w.normal_(std=std)
        x[::7] = 0
        ref = _overlap_square(
            x, g, w, 256, 256, False, True, 2048, False, False, True, True, inv
        )
        r, f = _published_peaks(x, *summaries((g, w)), len(g), False)
        args = (x, g, w, r, f, inv, 256, 256, reverse)
        out = (r, f, *_published_grid(*args))
        for a, b in zip(out, ref, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    torch.library.opcheck(
        _published_grid,
        args,
        test_utils=(
            "test_faketensor",
            "test_autograd_registration",
            "test_aot_dispatch_dynamic",
        ),
    )
    with pytest.raises(ValueError, match="panel"):
        _published_grid(x, g, w, r, f, inv, 384, 256, reverse)


@gpu
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("graph_cast", [False, True])
@pytest.mark.parametrize("early_quarters", [4, 1])
def test_published_grads(compiled, graph_cast, early_quarters):
    args, ids, inv, dy = inputs(SHAPE)
    _x, g, w, _v = args
    peaks = summaries((g, w))

    def baseline(x, g, w, v):
        return dynamic("nv", PLAN, x, g, w, (ids, v, inv))

    def proposed(x, g, w, v):
        return published_situ_experts(
            x,
            g,
            w,
            (ids, v, inv),
            peaks,
            schedule=replace(PLAN, dx_panel=128) if graph_cast else PLAN,
            graph_cast=graph_cast,
            early_quarters=early_quarters,
        )

    if compiled:
        # Each independent policy deliberately specializes three gradient masks.
        # Don't share the same code object's recompile budget across policies.
        torch.compiler.reset()
        baseline, proposed = [
            torch.compile(fn, fullgraph=True, dynamic=False)
            for fn in (baseline, proposed)
        ]
    for mask in (
        (True, True, True, True),
        (True, False, False, False),
        (False, True, True, True),
    ):
        tensors = tuple(
            a.detach().requires_grad_(active)
            for a, active in zip(args, mask, strict=True)
        )
        targets = tuple(t for t in tensors if t.requires_grad)
        results = []
        for fn in (baseline, proposed):
            torch.manual_seed(191)
            y = fn(*tensors)
            results.append(
                (y, *torch.autograd.grad(y, targets, dy), torch.cuda.get_rng_state())
            )
        torch.testing.assert_close(*results, rtol=0, atol=0)


@gpu
def test_published_contract():
    (x, g, w, v), ids, inv, _ = inputs(SHAPE)
    peaks = summaries((g, w))
    with pytest.raises(ValueError, match="graph_cast"):
        published_situ_experts(
            x, g, w, (ids, v, inv), peaks, schedule=PLAN, graph_cast=1
        )
    for p, s in (
        (peaks[::-1], PLAN),
        (peaks, replace(PLAN, dx_panel=None)),
        (peaks, replace(PLAN, joint_scatter=False)),
    ):
        with pytest.raises(ValueError):
            published_situ_experts(x, g, w, (ids, v, inv), p, schedule=s)


@gpu
@torch.no_grad()
@pytest.mark.parametrize("combine", [True, False])
def test_panel_ownership(combine):
    from benchmarks.probe_situ_h128_movement import inputs as panel_inputs
    from rtx.experimental_situ_moe import _project_panels

    args = panel_inputs(SHAPE, combine)

    def project(**kw):
        return _project_panels(*args, 128, True, combine, combine, **kw)

    ref = project()
    assert torch.isfinite(ref).all() and ref.any()
    for vector, lanes, threads in ((4, 16, 64), (8, 8, 128), (8, 16, 256)):
        out = project(vector=vector, lanes=lanes, threads=threads, wide_dx=not combine)
        torch.testing.assert_close(ref, out, atol=0, rtol=0)
    if combine:
        with pytest.raises(ValueError, match="wide_dx"):
            project(wide_dx=True)
    with pytest.raises(ValueError, match="ownership"):
        project(vector=16)
