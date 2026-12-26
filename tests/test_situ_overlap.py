"""A square expert bank can share its packing grid with the next scan."""

from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu
from test_situ_experts import case

from rtx.autotune.situ_experts import _space
from rtx.experimental_situ_eden import _peaks
from rtx.experimental_situ_moe import (
    SiTUExpertSchedule,
    _overlap_square,
    _square_weights,
    situ_eden_routed_experts,
)

BASE = SiTUExpertSchedule(
    scatter_input=True,
    weights_first=True,
    grouped_scales=True,
    adjoint="paired_wide",
    x_tile="64x64x256",
    z_tile="64x32x128",
    scatter_dy=True,
    dy_tile="64x64x256",
    down_panel=128,
    dx_panel=128,
)


def test_overlap_scope():
    plan = replace(BASE, overlap_scan="gate")
    for config in (
        replace(plan, overlap_scan="other"),
        replace(plan, weights_first=False),
        replace(plan, adjoint="wide_refine", scatter_dy=False),
    ):
        with pytest.raises(ValueError, match="overlap_scan"):
            config.plan(square_weights=True, rotation_size=16)
    assert plan.plan(
        square_weights=True, rotation_size=16, fixed_weight_scale=True
    ).fixed_weight_scale
    with pytest.raises(ValueError, match="overlap_scan"):
        plan.plan(rotation_size=16)
    for capacity in (256, 512, 1024, 1280):
        kw = {"rotation_size": 16, "square_weights": True, "down_panels": (0, 384)}
        assert "overlap_scan" not in _space(capacity, 128, "hidden", **kw)[0]
        axes, seeds = _space(capacity, 128, "hidden", scatter_eligible=True, **kw)
        assert (
            {s.overlap_scan for s in seeds}
            == set(axes["overlap_scan"])
            == {
                "",
                "gate",
                "down",
                "gate_cta",
                "down_cta",
                "gate_stream",
                "down_stream",
            }
        )
        assert any(
            s.overlap_scan == ("down" if capacity < 512 else "gate") for s in seeds[:8]
        )
        fixed_axes, fixed_seeds = _space(
            capacity,
            128,
            "hidden",
            scatter_eligible=True,
            fixed_weight_scale=True,
            **kw,
        )
        assert (
            set(fixed_axes["overlap_scan"])
            == {s.overlap_scan for s in fixed_seeds}
            == {"", "gate", "down"}
        )
        _, large = _space(
            capacity,
            128,
            "hidden",
            scatter_eligible=True,
            weight_bytes=72 * 2**20,
            **kw,
        )
        first = "down" if capacity < 512 else "gate"
        assert {first, first + "_cta", first + "_stream"} <= {
            s.overlap_scan for s in large[:8]
        }
        with pytest.raises(ValueError, match="overlap_scan"):
            replace(plan, overlap_scan="down_stream").plan(
                square_weights=True, rotation_size=16, fixed_weight_scale=True
            )
        if capacity >= 1024:
            assert "gate_cta" in [s.overlap_scan for s in seeds[:8]]
        with pytest.raises(ValueError, match="overlap_scan"):
            replace(plan, overlap_scan="gate_cta").plan(
                square_weights=True, rotation_size=16, fixed_weight_scale=True
            )
        for s in seeds:
            s.plan(square_weights=True, rotation_size=16)


@gpu
@pytest.mark.parametrize(
    "first, compiled, offset",
    [(True, True, 0), (False, True, 0), (True, False, 1), (False, False, 1)],
)
@pytest.mark.parametrize(
    "fixed,block,stream",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, True, True),
    ],
)
def test_pack_bytes(first, compiled, offset, fixed, block, stream):
    torch.manual_seed(146)
    e, d, n = 3, 768, 384

    def data(*shape):
        size = torch.Size(shape).numel()
        return torch.empty(size + offset, device="cuda", dtype=torch.bfloat16)[
            offset:
        ].view(*shape)

    x, g, w = data(n, d), data(e, 256, d), data(e, d, 128)

    def pack():
        return _overlap_square(
            x, g, w, 384, 256, first, True, 2048, compiled, fixed, block, stream
        )

    with torch.cuda.stream(torch.cuda.Stream()):
        x.zero_()
        g.zero_()
        w.zero_()
        pack()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=torch.cuda.current_stream()):
            out = pack()
        for std in (0, 1e-25, 0.02, 1, 1e-8):
            for v in (x, g, w):
                v.normal_(std=std)
            g[0, 0, 0] = -7 * std
            w[-1, -1, -1] = 9 * std
            gu, down = g.flatten(0, 1), w.flatten(0, 1)
            r, _, f = _peaks(x, gu, down, 0.5, compiled, e, fixed)
            ref = [
                r,
                f,
                *_square_weights(gu, f[1:2], e, True, True, 384),
                *_square_weights(down, f[3:], e, False, True, 256),
            ]
            for v in out:
                v.view(torch.uint8).fill_(0xA5)
            gr.replay()
            for actual, expected in zip(out, ref, strict=True):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        if not offset and first:
            torch.library.opcheck(
                _overlap_square,
                (x, g, w, 384, 256, first, True, 2048, compiled, fixed, block, stream),
            )


@gpu
@pytest.mark.parametrize(
    "order,mode",
    [
        ("gate", "all"),
        ("down", "all"),
        ("gate", "x"),
        ("down", "weight"),
        ("gate", "route"),
    ],
)
@pytest.mark.parametrize(
    "fixed,block,stream",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, True, True),
    ],
)
def test_gradients(order, mode, fixed, block, stream):
    # Each case closes over a separate immutable schedule. Isolate the
    # compiled pairs without changing the process-wide recompile limit.
    if mode == "all":
        torch.compiler.reset()
    if block:
        order += "_stream" if stream else "_cta"
    args, ids, inv, dy = case(128)
    active = {"all": range(4), "x": (0,), "weight": (1, 2), "route": (3,)}[mode]
    args = tuple(t.detach().requires_grad_(i in active) for i, t in enumerate(args))

    def layer(plan):
        def run(x, g, w, v):
            return situ_eden_routed_experts(
                x,
                g,
                w,
                (ids, v, inv),
                schedule=plan,
                square_weights=True,
                fixed_weight_scale=fixed,
                rotation_size=16,
                route_gradient="hidden",
            )

        if mode == "all":
            return torch.compile(
                run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
        return run

    def run(fn):
        torch.manual_seed(719)
        y = fn(*args)
        gradients = torch.autograd.grad(y, tuple(args[i] for i in active), dy)
        return y, gradients, torch.cuda.get_rng_state()

    actual = layer(replace(BASE, overlap_scan=order))
    expected = layer(BASE)
    torch.testing.assert_close(run(actual), run(expected), rtol=0, atol=0)


@gpu
def test_interleaved_weight_policies():
    """A later forward cannot invalidate the first packed bank or its scales."""
    a, ids, inv, dy = case(128)
    other = tuple(t.detach().clone().mul_(0.375).requires_grad_() for t in a)

    def run(schedule):
        torch.manual_seed(491)

        def layer(args, fixed):
            x, g, w, v = args
            return situ_eden_routed_experts(
                x,
                g,
                w,
                (ids, v, inv),
                schedule=schedule,
                route_gradient="hidden",
                rotation_size=16,
                square_weights=True,
                fixed_weight_scale=fixed,
            )

        y = layer(a, True)
        z = layer(other, False)
        gz = torch.autograd.grad(z, other, dy)
        gy = torch.autograd.grad(y, a, dy)
        return y, z, gy, gz, torch.cuda.get_rng_state()

    torch.testing.assert_close(
        run(replace(BASE, overlap_scan="gate")), run(BASE), rtol=0, atol=0
    )


def test_early_fma_pair():
    from rtx.autotune.situ_experts import _serialize

    axes, plans = _space(
        1280,
        128,
        "hidden",
        panels=(384, 0, 256, 128),
        down_panels=(384, 0, 256, 128),
        packed_x_bytes=46080 * 768 * 9 // 16,
        rotation_size=16,
        square_weights=True,
        scatter_eligible=True,
    )
    assert "fma" in axes["gate"] and axes["wide_down"] == (False, True)
    pair = next(p for p in plans[:8] if p.gate == "fma" and p.wide_down)
    assert pair.overlap_scan == "gate_cta" and pair.down_panel == 384
    assert replace(pair, wide_down=False) in plans
    assert replace(pair, gate="tma") in plans
    for plan in plans:
        plan.plan(square_weights=True, rotation_size=16)
        assert SiTUExpertSchedule(**_serialize(plan)) == plan
        assert ("wide_down" in _serialize(plan)) == plan.wide_down
    for invalid in (replace(pair, wide_down=1), replace(pair, down_panel=0)):
        with pytest.raises(ValueError, match="wide_down"):
            invalid.plan(square_weights=True, rotation_size=16)
    with pytest.raises(ValueError, match="wide_down"):
        SiTUExpertSchedule(wide_down=True, down_panel=128).plan()


@gpu
@pytest.mark.parametrize("gate,wide", [("tma", True), ("fma", False), ("fma", True)])
def test_fma_and_wide_down(gate, wide):
    args, ids, inv, dy = case(256, 512)

    def run(plan):
        torch.manual_seed(888)
        y = situ_eden_routed_experts(
            *args[:3],
            (ids, args[3], inv),
            schedule=plan,
            route_gradient="hidden",
            rotation_size=16,
            square_weights=True,
        )
        return y, torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state()

    plan = replace(BASE, gate=gate, wide_down=wide)
    for std in (0.02, 0.1, 0.003):
        with torch.no_grad():
            args[1].normal_(std=std)
            args[2].normal_(std=std)
        torch.testing.assert_close(run(plan), run(BASE), rtol=0, atol=0)


def test_joint_scatter_scope():
    from rtx.autotune.situ_experts import _serialize

    plan = replace(BASE, overlap_scan="gate_cta", joint_scatter=True)
    assert plan.plan(square_weights=True, rotation_size=16).joint_scatter
    for bad in (
        replace(plan, grouped_scales=False),
        replace(plan, joint_scatter=1),
        replace(plan, overlap_scan="gate"),
    ):
        with pytest.raises(ValueError, match="joint_scatter"):
            bad.plan(square_weights=True, rotation_size=16)
    opts = {
        "square_weights": True,
        "rotation_size": 16,
        "panels": (384, 0, 256, 128),
        "down_panels": (384, 0, 256, 128),
        "packed_x_bytes": 46080 * 768 * 9 // 16,
    }
    for eligible, fixed in [(False, False), (True, True), (True, False)]:
        axes, seeds = _space(
            1280,
            128,
            "hidden",
            scatter_eligible=eligible,
            fixed_weight_scale=fixed,
            **opts,
        )
        assert ("joint_scatter" in axes) == (eligible and not fixed)
        for seed in seeds:
            seed.plan(square_weights=True, rotation_size=16, fixed_weight_scale=fixed)
            assert SiTUExpertSchedule(**_serialize(seed)) == seed
            assert ("joint_scatter" in _serialize(seed)) == seed.joint_scatter
        if eligible and not fixed:
            joined = next(s for s in seeds[:8] if s.joint_scatter)
            assert joined.wide_down and joined.gate == "fma"
            assert replace(joined, joint_scatter=False) in seeds[:8]


@gpu
@pytest.mark.parametrize(
    "first,stream,k",
    [(True, False, 1), (True, True, 6), (False, False, 4), (False, True, 8)],
)
def test_joint_scatter_replay(first, stream, k):
    from rtx.experimental_situ_moe import _scatter

    n, d, e = 384, 768, 3
    torch.manual_seed(73)
    x, g, w = [
        torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        for shape in [(n, d), (e, 256, d), (e, d, 128)]
    ]
    args = (x, g, w, 384, 256, first, True, 2048, True, False, True, stream)
    stream_ctx = torch.cuda.Stream()
    stream_ctx.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream_ctx):
        inv = torch.randperm(n * k, device="cuda").view(n, k)
        for t in (x, g, w):
            t.zero_()
        _overlap_square(*args, inv)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = _overlap_square(*args, inv)
        for std in (0.0, 1e-25, 0.02, 1.0):
            for t in (x, g, w):
                t.normal_(std=std)
            inv.copy_(torch.randperm(n * k, device="cuda").view(n, k))
            ref = _overlap_square(*args)
            ref.extend(_scatter(x, ref[1][:1], ref[0], inv, True))
            for buf in out:
                buf.view(torch.uint8).fill_(165)
            graph.replay()
            for actual, expected in zip(out, ref, strict=True):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        if k == 6:
            torch.library.opcheck(_overlap_square, (*args, inv))
    torch.cuda.current_stream().wait_stream(stream_ctx)


@gpu
@pytest.mark.parametrize("order", ["down_cta", "gate_stream"])
def test_joint_step_gradients(order):
    torch.compiler.reset()
    args, ids, inv, dy = case(256, 512)

    def layer(plan):
        def run(x, g, w, v):
            return situ_eden_routed_experts(
                x,
                g,
                w,
                (ids, v, inv),
                schedule=plan,
                square_weights=True,
                rotation_size=16,
                route_gradient="hidden",
            )

        return torch.compile(
            run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

    def step(fn):
        torch.manual_seed(719)
        y = fn(*args)
        gradients = torch.autograd.grad(y, args, dy)
        return y, gradients, torch.cuda.get_rng_state()

    plan = replace(BASE, overlap_scan=order, gate="fma", wide_down=True)
    actual = layer(replace(plan, joint_scatter=True))
    expected = layer(plan)
    for scale in (0.02, 0.001):
        with torch.no_grad():
            args[1].normal_(std=scale)
            args[2].normal_(std=scale)
        torch.testing.assert_close(step(actual), step(expected), rtol=0, atol=0)


@pytest.mark.parametrize("capacity", [512, 1024])
def test_small_joint_scatter_opening(capacity):
    _, seeds = _space(
        capacity,
        128,
        "hidden",
        square_weights=True,
        rotation_size=16,
        scatter_eligible=True,
        packed_x_bytes=32 * capacity * 512 * 9 // 16,
        weight_bytes=32 * 512 * 384 * 2,
        down_panels=(0, 256) if capacity == 1024 else (0,),
    )
    first = {(s.gate, s.down_panel) for s in seeds[:8] if s.joint_scatter}
    assert first == {("tma", 0), ("register", 0) if capacity == 512 else ("tma", 256)}


def test_paired_fma_scope():
    plan = SiTUExpertSchedule(adjoint="paired_fma")
    for square, rotation in [(False, 16), (True, 128)]:
        with pytest.raises(ValueError, match="paired_fma"):
            plan.plan(square_weights=square, rotation_size=rotation)
    assert plan.plan(square_weights=True, rotation_size=16).paired_mode == "paired_fma"
    for h in (128, 256):
        assert (
            "paired_fma" not in _space(h, h, "hidden", rotation_size=16)[0]["adjoint"]
        )
    for capacity in (512, 1024):
        axes, seeds = _space(
            capacity,
            128,
            "hidden",
            square_weights=True,
            rotation_size=16,
            scatter_eligible=True,
            packed_x_bytes=32 * capacity * 512 * 9 // 16,
            weight_bytes=32 * 512 * 384 * 2,
            down_panels=(0, 256) if capacity == 1024 else (0,),
        )
        assert "paired_fma" in axes["adjoint"]
        candidate = next(p for p in seeds[:8] if p.adjoint == "paired_fma")
        assert candidate.joint_scatter and not candidate.down_panel
        assert replace(candidate, adjoint="paired_wide") in seeds[:8]


@gpu
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("stream_reads", [False, True])
@pytest.mark.parametrize("rows", [16, 32])
def test_corrected_derivative_bytes(wide, stream_reads, rows):
    from rtx.experimental_situ_eden import _alloc
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.situ_eden_adjoint import CorrectedDerivative, Derivative

    torch.manual_seed(185)
    capacity, experts, h = 256, 4, 128
    m = capacity * experts
    dz = torch.empty(m, h, device="cuda")
    pre = torch.empty(m, h, 2, device="cuda", dtype=torch.bfloat16)
    eq = torch.rand(m, device="cuda")
    sx, sw = torch.rand(2, 128, device="cuda")
    q = torch.randint(256, (m, h // 2), device="cuda", dtype=torch.uint8)
    scale = torch.randint(8, 126, (m, h // 16), device="cuda", dtype=torch.uint8)

    def run(cls):
        tile = rows if cls is CorrectedDerivative else 32
        op = cls(
            "paired",
            tile,
            threads=tile * 8,
            vpl=16,
            rotation_size=16,
            capacity=capacity,
            refine=True,
            route_dot=True,
            wide_loads=wide,
            stream_reads=stream_reads and cls is CorrectedDerivative,
            reuse_gate=True,
        )
        out = [
            *_alloc(dz, m, 2 * h, True),
            *_alloc(dz, 2 * h * experts, capacity, True),
            dz.new_empty(m),
        ]
        launch(op, m, h, dz, eq, pre, sx, sw, *out, q, scale)
        return out

    for sigma, spread in [
        (1e-30, 1.0),
        (1e-24, 0.1),
        (0.2, 3.0),
        (1e-4, 60.0),
        (0.01, 1.0),
        (0.0, 0.0),
    ]:
        dz.normal_(std=sigma)
        pre.normal_(std=spread)
        pre[::7, ::3, 0] = -0.0
        dz[1::3, ::2] = 0.0
        dz[::8] = -0.0
        for a, b in zip(run(CorrectedDerivative), run(Derivative), strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize(
    "capacity,channels,experts,down_panels",
    [
        (512, 1024, 64, (0, 512)),
        (1024, 512, 32, (0, 256)),
        (1280, 768, 36, (384, 0, 256, 128)),
    ],
)
def test_last_use_opening(capacity, channels, experts, down_panels):
    opts = {
        "rotation_size": 16,
        "square_weights": True,
        "scatter_eligible": True,
        "down_panels": down_panels,
        "packed_x_bytes": experts * capacity * channels * 9 // 16,
        "weight_bytes": experts * channels * 384 * 2,
    }
    axes, plans = _space(capacity, 128, "hidden", **opts)
    assert "paired_stream" in axes["adjoint"]
    hinted = next(p for p in plans[:8] if p.adjoint == "paired_stream")
    assert hinted.joint_scatter and hinted.scatter_dy
    assert replace(hinted, adjoint="paired_wide") in plans[:8]
    if channels == 512:
        assert replace(hinted, adjoint="paired_fma") in plans[:8]
    for changes in ({"fixed_weight_scale": True}, {"scatter_eligible": False}):
        axes, plans = _space(capacity, 128, "hidden", **(opts | changes))
        assert "paired_stream" not in axes["adjoint"]
        assert not any(p.adjoint == "paired_stream" for p in plans)
    for square, rotation in [(False, 16), (True, 128)]:
        with pytest.raises(ValueError, match="paired_stream"):
            SiTUExpertSchedule(adjoint="paired_stream").plan(
                square_weights=square, rotation_size=rotation
            )


@pytest.mark.parametrize(
    "experts,capacity,width", [(64, 2048, 1024), (64, 4096, 1024), (128, 1024, 768)]
)
def test_large_pool_panel_contrast(experts, capacity, width):
    from rtx.experimental_situ_moe import _dx_panels

    rows = experts * capacity
    panels = _dx_panels(rows, width, 4)
    axes, plans = _space(
        capacity,
        128,
        "hidden",
        panels=panels,
        down_panels=panels,
        packed_x_bytes=rows * width * 9 // 16,
        weight_bytes=experts * width * 384 * 2,
        scatter_eligible=True,
        square_weights=True,
        rotation_size=16,
    )
    narrow = next(
        p
        for p in plans[:8]
        if p.joint_scatter and p.adjoint == "paired_stream" and p.down_panel == 128
    )
    assert narrow.wide_down and narrow.gate == "fma"
    assert "64x64x128_stripe64" in axes["dy_tile"]
    assert narrow.dx_panel == 128
    assert replace(narrow, dy_tile="64x64x128_stripe64") in plans[:8]
    assert replace(narrow, down_panel=width // 2) in plans[:8]
    for p in plans[:8]:
        p.plan(square_weights=True, rotation_size=16)
