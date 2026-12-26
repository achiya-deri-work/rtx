"""Independent batched oracle and integration checks for SiTU experts."""

from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu, quant46, rotate

from benchmarks.reference_ms_eden import finalize_scales, prepare_extended
from rtx._nvfp4_mlp_reference import situ
from rtx.constrained import ConstrainedMoE
from rtx.experimental_ms_eden_mlp import DEFAULT
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts
from rtx.moe import BalancedMoE
from rtx.routing import BalancedRouting


def test_options():
    opts = {
        "backend": "nvfp4_situ_eden",
        "top_k": 2,
        "shared_hidden_features": 128,
        "autotune": "off",
        "device": "meta",
    }
    for d, h in ((192, 128), (256, 64)):
        with pytest.raises(ValueError, match="divisible"):
            BalancedMoE(d, 4, h, **opts)
    with pytest.raises(ValueError, match="packed state"):
        BalancedMoE(256, 4, 128, backward_state="mxfp8", **opts)
    with pytest.raises(ValueError, match="nvfp4_situ_eden"):
        BalancedMoE(
            256, 4, 128, situ_route_gradient="hidden", **{**opts, "backend": "mxfp8"}
        )
    assert BalancedMoE(256, 4, 128, **opts).save_expert_output
    hidden = BalancedMoE(256, 4, 128, situ_route_gradient="hidden", **opts)
    assert not hidden.save_expert_output
    for size in (False, 8, 64, 16.0):
        with pytest.raises(ValueError, match="rotation_size"):
            BalancedMoE(
                256,
                4,
                128,
                situ_route_gradient="hidden",
                situ_rotation_size=size,
                **opts,
            )
    with pytest.raises(ValueError, match="hidden"):
        BalancedMoE(256, 4, 128, situ_rotation_size=16, **opts)
    with pytest.raises(ValueError, match="adjoint"):
        SiTUExpertSchedule(adjoint="bad").plan()
    with pytest.raises(ValueError, match="reverse_x"):
        SiTUExpertSchedule(reverse_x=1).plan()
    with pytest.raises(ValueError, match="fusion"):
        SiTUExpertSchedule(partner_fusion="unknown").plan(rotation_size=16)
    with pytest.raises(ValueError, match="RHT16"):
        SiTUExpertSchedule(partner_fusion="both").plan()
    with pytest.raises(ValueError, match="packed scales"):
        SiTUExpertSchedule(partner_fusion="down", pack_scales=False).plan(
            rotation_size=16
        )


def case(c=131, d=256, h=128):
    torch.manual_seed(270)
    e = 4
    n = 2 * c

    def bf(*shape, std=1):
        return (std * torch.randn(*shape, device="cuda")).bfloat16().requires_grad_()

    x = bf(n, d)
    gu = bf(e, 2 * h, d, std=0.035)
    w = bf(e, d, h, std=0.035)
    ids = torch.cat([torch.randperm(n, device="cuda") for _ in range(2)]).view(e, c)
    inv = ids.view(2, n).argsort(1)
    inv[1] += n
    weights = torch.rand((e, c), device="cuda", requires_grad=True)
    return (
        (x, gu, w, weights),
        ids,
        inv.T.contiguous(),
        torch.randn((d, n), device="cuda").T,
    )


@torch.no_grad()
def reference(args, ids, dy, hidden=False, rotation_size=128, square_weights=False):
    x, gu, w, weights = args
    _e, c = ids.shape
    m = (c + 127) // 128 * 128

    def pad(t):
        return torch.nn.functional.pad(t, (0, 0, 0, m - c))

    def pack(t, square=False):
        f = t.abs().amax().clamp_min(1e-20) / 1536
        return quant46(t.flatten(0, -2), f, square).reshape_as(t), f

    r = x.float().abs().amax(1, keepdim=True).clamp(2**-12, 2**12).sqrt()
    a, fa = pack(x.float() / r)
    a = pad(a[ids])
    r = torch.nn.functional.pad(r[ids], (0, 0, 0, m - c), value=1)
    g, fg = pack(gu.float(), square_weights)
    b, fb = pack(w.float(), square_weights)
    pre = (a @ g.mT) * r
    z = quant46(situ(*pre.chunk(2, -1), DEFAULT)[0], 1 / 16, False)
    out = (z @ b.mT).bfloat16().float()[:, :c]

    def scatter(t):
        return torch.zeros_like(x, dtype=torch.float32).index_add_(
            0, ids.flatten(), t.flatten(0, 1)
        )

    y = scatter(out * weights[:, :, None])
    dr = (dy[ids] * out).sum(-1)
    grad = pad((dy[ids] * weights[:, :, None]).bfloat16().float())
    n, p = grad.numel() // 16, pre.numel() // 16
    tokens = torch.nn.functional.pad(
        dy.bfloat16().float(), (0, 0, 0, (-x.shape[0]) % 128)
    )
    b_count = tokens.numel() // 16 if hidden else n
    draw = torch.rand(512 + n + b_count + 2 * p, device=x.device)
    signs = iter(2 * (draw[:512].view(4, 128) >= 0.5).float() - 1)
    draws = iter(draw[512:].split((n, b_count, p, p)))

    def left(t, s):
        b = prepare_extended(
            (t if s is None else rotate(t, s, rotation_size)).reshape(-1, t.shape[-1])
        )
        codes, outer = finalize_scales(
            b.corrected_scales, next(draws).view_as(b.corrected_scales)
        )
        return (b.values * codes.float().unsqueeze(-1) * outer).reshape_as(t)

    def mm(t, v, f, reuse=False):
        s = next(signs)
        if reuse:
            return left(t, None) @ v
        lhs = left(t, s)
        return lhs @ quant46(rotate(v.mT, s, rotation_size), f * 32, False).mT

    if hidden:
        weight = pad(weights[:, :, None])
        # Reconstruct the largest local scale from the simulated forward.
        groups = situ(*pre.chunk(2, -1), DEFAULT)[0].view(-1, 16)

        def candidate(grid):
            from benchmarks.reference_ms_eden import fp4_rne

            sf = (
                (groups.abs().amax(-1, keepdim=True) * 16 / grid)
                .clamp(2**-6, 448)
                .to(torch.float8_e4m3fn)
                .float()
            )
            reconstructed = fp4_rne(groups * (sf / 16).reciprocal()) * (sf / 16)
            return sf, (groups - reconstructed).square().sum(-1, keepdim=True)

        s4, e4 = candidate(4)
        s6, e6 = candidate(6)
        bound = torch.where(e4 < e6, s4, s6).amax() * 6 / 16 * weight.abs().max()
        dd = mm(
            pad(tokens[ids]).mT,
            z * weight,
            (bound * 12 / (4 * 448 * 32)).clamp_min(1e-20),
        )
        s = next(signs)
        projected = (
            pad(left(tokens, None)[ids]) @ b
            if square_weights
            else (
                pad(left(tokens, s)[ids])
                @ quant46(rotate(b.mT, s, rotation_size), fb * 32, False).mT
            )
        )
        dr = (projected * z).sum(-1)[:, :c]
        dh = projected * weight
    else:
        dd = mm(grad.mT, z, 1 / 16)
        dh = mm(grad, b, fb)
    _, dg, du = situ(*pre.bfloat16().float().chunk(2, -1), DEFAULT)
    dp = torch.cat((dh * dg * r, dh * du * r), -1)
    dx = scatter((mm(dp, g, fg, square_weights) / r).bfloat16().float()[:, :c])
    return y, dx, mm(dp.mT, a, fa), dd, dr


@gpu
@pytest.mark.parametrize(
    "adjoint,gate",
    [
        ("strips", "pingpong"),
        ("strips_wide", "tma"),
        ("alternating", "pingpong"),
        ("wide_refine", "tma"),
        ("wide_bank", "pingpong"),
    ],
)
def test_grouped_oracle(adjoint, gate):
    args, ids, inv, dy = case()
    plan = SiTUExpertSchedule(adjoint=adjoint, gate=gate)
    state = torch.cuda.get_rng_state()
    out = situ_eden_routed_experts(
        *args[:3], BalancedRouting(ids, args[3], inv), schedule=plan
    )
    actual = (out, *torch.autograd.grad(out, args, dy))
    torch.cuda.set_rng_state(state)
    ref = reference(args, ids, dy)
    for name, t, r in zip(
        ("out", "dx", "gate_up", "down", "route"), actual, ref, strict=True
    ):
        err = (t.float() - r).norm() / r.norm()
        assert err < 0.025, (name, err)


@gpu
@pytest.mark.parametrize(
    "cls,opts",
    [
        (BalancedMoE, {"top_k": 2, "autotune": "off"}),
        (ConstrainedMoE, {"min_routes": 1, "max_routes": 3, "mean_routes": 1.5}),
    ],
)
@pytest.mark.parametrize("policy", ["output", "hidden", "square", "fixed"])
def test_module(cls, opts, tmp_path, policy):
    fixed = policy == "fixed"
    square = policy in ("square", "fixed")
    if square:
        policy = "hidden"
    from rtx.autotune.effort import AutotunePolicy

    model = cls(
        256,
        4,
        128,
        shared_hidden_features=128,
        backend="nvfp4_situ_eden",
        device="cuda",
        situ_route_gradient=policy,
        situ_square_weights=square,
        situ_fixed_weight_scale=fixed,
        situ_shared_rotation_size=16 if fixed else 128,
        situ_rotation_size=16 if policy == "hidden" else 128,
        **opts,
    )
    torch.nn.init.normal_(model.router.projection_weight, std=0.02)
    x = torch.randn((512, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    budget = replace(AutotunePolicy.preset("quick"), max_trials=1)
    state = torch.cuda.get_rng_state()
    model.autotune_(x, tuning_policy=budget, output_dir=tmp_path)
    assert torch.equal(torch.cuda.get_rng_state(), state)
    assert model._situ_plans and model._situ_shared_plans
    cached = model.autotune_experts_(x, tuning_policy=budget, output_dir=tmp_path)
    assert cached.evaluated_trials == 0 and cached.session_id == "cache"
    assert torch.equal(torch.cuda.get_rng_state(), state)
    assert all(t.grad is None for t in (x, *model.parameters()))
    compiled = torch.compile(
        model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    out = compiled(x)
    assert out.shape == x.shape and out.dtype == x.dtype
    out.float().square().sum().backward()
    for t in (x, *model.parameters()):
        assert torch.isfinite(t.grad).all() and t.grad.count_nonzero() > 0


@gpu
@pytest.mark.parametrize(
    "policy,paired",
    [("output", False), ("hidden", False), ("hidden", True), ("square", True)],
)
@pytest.mark.parametrize("panel", [0, 128])
def test_padding_partial_and_replay(policy, paired, panel):
    square = policy == "square"
    if square:
        policy = "hidden"
    from benchmarks.compare_situ_backward import capture

    with torch.cuda.stream(torch.cuda.Stream()):
        adjoint = (
            ("wide_route" if panel else "strips_wide")
            if policy == "hidden"
            else "wide_refine"
        )
        if paired:
            adjoint = "paired"
        args, ids, inv, dy = case(c=129)
        x, g, w, v = args
        # A dummy slot may alias a live token. Only the inverse authorizes it.
        inv[ids[0, 0], 0] = -1

        def run(x, g, w, v):
            return situ_eden_routed_experts(
                x,
                g,
                w,
                BalancedRouting(ids, v, inv),
                route_gradient=policy,
                square_weights=square,
                rotation_size=16 if (panel or paired) and policy == "hidden" else 128,
                schedule=SiTUExpertSchedule(
                    adjoint=adjoint,
                    dx_panel=panel,
                    reverse_x=bool(panel),
                    down_peaks=policy == "hidden",
                    packed_gather=policy == "hidden" and not panel,
                    partner_fusion="both" if paired else "none",
                ),
            )

        first = run(*args)
        second = run(x * 0, g, w, v)
        assert second.count_nonzero() == 0
        second_grads = torch.autograd.grad(second, args, dy)
        assert all(t.count_nonzero() == 0 for t in second_grads)
        direct = torch.autograd.grad(first, args, dy)[-1]
        assert direct[0, 0] == 0
        dr = torch.autograd.grad(run(x.detach(), g.detach(), w.detach(), v), v, dy)[0]
        if policy == "output":
            torch.testing.assert_close(dr, direct, rtol=0, atol=0)
        else:
            # With only the router active we still recompute P from a fresh draw.
            assert dr[0, 0] == 0 and torch.isfinite(dr).all() and dr.count_nonzero() > 0
        for i in range(3):
            part = tuple(t if j == i else t.detach() for j, t in enumerate(args))
            grad = torch.autograd.grad(run(*part), part[i], dy)[0]
            assert torch.isfinite(grad).all() and grad.count_nonzero() > 0
        f, b, y, grad = capture(run, args, dy.contiguous())
        f.replay()
        b.replay()
        assert all(t.isfinite().all() for t in (y, *grad))
        prev = grad[0].clone()
        f.replay()
        b.replay()
        assert not torch.equal(prev, grad[0])
        assert grad[-1][0, 0] == 0
        with torch.no_grad():
            x.zero_()
        f.replay()
        b.replay()
        assert all(t.count_nonzero() == 0 for t in (y, *grad))


@gpu
@pytest.mark.parametrize("policy", ["output", "hidden"])
def test_balanced_packed(policy):
    module = BalancedMoE(
        256,
        4,
        128,
        top_k=2,
        shared_hidden_features=128,
        num_shared_experts=0,
        backend="nvfp4_situ_eden",
        situ_route_gradient=policy,
        autotune="off",
        device="cuda",
    )
    x = torch.randn(
        (2, 128, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    cu = torch.tensor([0, 128, 256], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(
        module(x).flatten(0, 1), module(x.flatten(0, 1), cu_seqlens=cu), rtol=0, atol=0
    )
    cu[1] = 94
    out = module(x.flatten(0, 1), cu_seqlens=cu)
    out.float().square().sum().backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero() > 0


@gpu
@pytest.mark.parametrize("width", [128, 768])
def test_slot_exchange_exact(width):
    """dRoute uses the original reduction order, dHidden uses rounded BF16."""
    from rtx.experimental_situ_eden import _prepare
    from rtx.experimental_situ_moe import _gather, _slot_grad
    from rtx.kernels.mxfp8_moe import compile_movement

    args, ids, inv, dy = case(c=131, d=width)
    inv[ids[2, 21], 1] = -1
    n = dy.size(0)
    dy = dy.contiguous()
    device = dy.device
    out = torch.randn((4 * 256, width), dtype=torch.bfloat16, device=device)
    w = args[-1].detach()
    signs = torch.rand(128, device=device)
    inputs = [
        torch.zeros((n, width // 2), device=device, dtype=torch.uint8),
        torch.zeros((n, width // 16), device=device, dtype=torch.float8_e4m3fn),
        torch.ones(n, device=device),
        ids,
        inv,
    ]
    *_, index = _gather(*inputs)
    slots, dr, packed, tmp = _slot_grad(dy, out, w, index, signs)
    ref, route_grad = torch.empty_like(slots), torch.empty_like(w)
    compile_movement(n, width, 4, 131, 2, 128, "slot_grad", "flat", 256, True)(
        dy, ids, inv, w, out, ref, route_grad
    )
    q, t = _prepare(ref, [signs], "dx")
    for got, want in zip(
        (slots, dr, packed, tmp), (ref, route_grad, q, t), strict=True
    ):
        assert torch.equal(got, want)
    assert dr[2, 21] == 0
    assert (index.view(4, 256)[:, 131:] == -1).all()


@pytest.mark.parametrize("policy", ["output", "hidden"])
def test_meta_shapes(policy):
    def bf(*shape):
        return torch.empty(
            shape, device="meta", dtype=torch.bfloat16, requires_grad=True
        )

    x, gu, w = bf(262, 384), bf(4, 256, 384), bf(4, 384, 128)
    v = torch.empty((4, 131), device="meta", requires_grad=True)
    route = BalancedRouting(v.long(), v, v.long().view(262, 2))
    for invalid in (-128, 64, 256, True):
        with pytest.raises(ValueError, match="Invalid dX panel width"):
            situ_eden_routed_experts(
                x,
                gu,
                w,
                route,
                route_gradient=policy,
                schedule=SiTUExpertSchedule(dx_panel=invalid),
            )
    y = situ_eden_routed_experts(x, gu, w, route, route_gradient=policy)
    assert y.shape == x.shape and y.dtype == torch.float32
    inputs = (x, gu, w, v)
    grads = torch.autograd.grad(y.sum(), inputs)
    for t, g in zip(inputs, grads, strict=True):
        assert (t.shape, t.dtype) == (g.shape, g.dtype)


@gpu
@pytest.mark.parametrize(
    "mode,h,rotation_size",
    [
        ("wide_refine", 256, 128),
        ("strips", 128, 128),
        ("wide_route", 256, 128),
        ("wide_route", 128, 128),
        ("strips_wide", 128, 128),
        ("wide_route", 128, 16),
        ("paired", 128, 16),
        ("strips_wide", 128, 16),
        ("strips", 128, 32),
        ("wide_refine", 256, 32),
    ],
)
def test_hidden_oracle(mode, h, rotation_size):
    args, ids, inv, dy = case(h=h)
    with torch.no_grad():
        # Zero weights still have a derivative. Negative slots also exercise
        # applying r before the token-axis Hadamard transform.
        args[-1][0, :5] = 0
        args[-1][1] *= -1
    route = BalancedRouting(ids, args[-1], inv)
    plan = SiTUExpertSchedule(
        adjoint=mode,
        down_peaks=h == 128,
        packed_gather=mode in ("strips_wide", "paired"),
        **(
            {"x_tile": "32x16", "dy_tile": "32x16", "pack_scales": True}
            if rotation_size == 16
            else {}
        ),
    )
    state = torch.cuda.get_rng_state()
    stored = []

    def save(t):
        stored.append(t.numel() * t.element_size())
        return t

    with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
        y = situ_eden_routed_experts(
            *args[:3],
            route,
            schedule=plan,
            route_gradient="hidden",
            rotation_size=rotation_size,
        )
    hidden_bytes = sum(stored)
    stored.clear()
    output_plan = (
        replace(plan, adjoint="wide_refine")
        if mode in ("wide_route", "paired")
        else plan
    )
    with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
        control = situ_eden_routed_experts(*args[:3], route, schedule=output_plan)
    assert sum(stored) - hidden_bytes == 1024 * 256 * 2
    assert torch.equal(control, y)
    actual = (y, *torch.autograd.grad(y, args, dy))
    assert actual[-1][0, :5].count_nonzero() == 5
    torch.cuda.set_rng_state(state)
    ref = reference(args, ids, dy, hidden=True, rotation_size=rotation_size)
    for name, t, r in zip(
        ("out", "dx", "gate_up", "down", "route"), actual, ref, strict=True
    ):
        err = (t.float() - r).norm() / r.norm()
        assert err < 0.025, (name, err)
    with torch.no_grad():
        exact = situ_eden_routed_experts(*args[:3], route, schedule=output_plan)
        assert torch.equal(exact, y)


@gpu
@pytest.mark.parametrize("h", [128, 256])
def test_route_dot_order(h):
    args, ids, inv, dy = case(c=129, h=h)
    route = BalancedRouting(ids, args[-1], inv)
    state = torch.cuda.get_rng_state()
    dy[::5] = 0
    dy[0, 0] = 512

    def evaluate(mode):
        torch.cuda.set_rng_state(state)
        y = situ_eden_routed_experts(
            *args[:3],
            route,
            route_gradient="hidden",
            schedule=SiTUExpertSchedule(adjoint=mode),
        )
        return (y, *torch.autograd.grad(y, args, dy))

    expected = evaluate("wide_refine")
    for mode in ("wide_route", "strips_wide"):
        for actual, ref in zip(evaluate(mode), expected, strict=True):
            assert actual.isfinite().all() and torch.equal(actual, ref)


def test_hidden_derivative_search():
    from rtx.autotune.situ_experts import _space

    for h, first in [(128, "strips_wide"), (256, "wide_route")]:
        axes, plans = _space(1024, h, "hidden")
        assert plans[0].adjoint == first
        assert (
            {p.adjoint for p in plans}
            == set(axes["adjoint"])
            == {"wide_route", "wide_refine", "strips_wide", "strips"}
        )
        assert "wide_route" not in _space(1024, h, "output")[0]["adjoint"]


@gpu
def test_hidden_weight_scale():
    # Reusing the unweighted outer can zero the entire small routed dW.
    args, ids, inv, dy = case(c=128)
    x, g, w, v = args

    def run(scale):
        route = BalancedRouting(ids, v * scale, inv)
        torch.manual_seed(132)
        y = situ_eden_routed_experts(x, g, w, route, route_gradient="hidden")
        return torch.autograd.grad(y, w, dy)[0]

    ref = run(1.0)
    assert ref.count_nonzero() > 0
    assert torch.equal(run(1 / 32) * 32, ref)
    assert run(0.0).count_nonzero() == 0


@gpu
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("rotation_size", [16, 32, 128])
def test_gradient_cast_pack(offset, rotation_size):
    from rtx.experimental_situ_eden import _prepare
    from rtx.experimental_situ_moe import _row_and_cast
    from rtx.kernels.mxfp8_saved import _compile

    torch.manual_seed(997)
    g = torch.randn(384 * 768 + offset, device="cuda")[offset:].view(384, 768)
    g[0, :128] = 0
    g[1, 0] = 1234
    signs = torch.rand(128, device="cuda")
    bf = g.bfloat16()
    actual = _row_and_cast(g, signs, rotation_size)
    before = _compile.cache_info()
    _row_and_cast(g, signs, rotation_size)
    assert _compile.cache_info().hits == before.hits + 1
    expected = (bf, *_prepare(bf, [signs], "dx", rotation_size=rotation_size))
    for t, ref in zip(actual, expected, strict=True):
        assert torch.equal(t, ref)


@gpu
@pytest.mark.parametrize("policy", ["output", "hidden"])
@pytest.mark.parametrize("width,panel", [(256, 128), (768, 384)])
def test_panel_dx(policy, width, panel):
    args, ids, inv, dy = case(d=width, h=128)
    route = BalancedRouting(ids, args[-1], inv)

    def run(p, reverse=False):
        plan = SiTUExpertSchedule(dx_panel=p, reverse_x=reverse)
        y = situ_eden_routed_experts(
            *args[:3], route, schedule=plan, route_gradient=policy
        )
        return y, *torch.autograd.grad(y, args, dy)

    state = torch.cuda.get_rng_state()
    expected = run(0)
    for reverse in (False, True):
        torch.cuda.set_rng_state(state)
        actual = run(panel, reverse)
        for result, ref in zip(actual, expected, strict=True):
            assert torch.equal(result, ref)


def test_panel_choices():
    from rtx.autotune.situ_experts import _space
    from rtx.experimental_situ_moe import _dx_panels

    assert _dx_panels(16384, 512, 4) == (0,)
    assert _dx_panels(122880, 768, 33) == (0,)
    for capacity, seed in [(1024, 384), (2048, 128)]:
        panels = _dx_panels(60 * capacity, 768, 4)
        assert panels[0] == seed
        axes, plans = _space(capacity, 256, "hidden", panels=panels)
        assert plans[0].dx_panel == seed
        assert (
            {p.dx_panel for p in plans} == set(axes["dx_panel"]) == {0, 128, 256, 384}
        )
        assert plans[1].dx_panel == 0


def test_reverse_x_space():
    from rtx.autotune.situ_experts import _space

    for policy, capacity in (("output", 2048), ("hidden", 1024), ("hidden", 2048)):
        axes, plans = _space(
            capacity,
            256,
            policy,
            panels=(128, 0, 256, 384),
            packed_x_bytes=60 * capacity * 768 * 9 // 16,
        )
        expected = policy == "hidden" and capacity == 2048
        assert plans[0].reverse_x is expected
        assert ("reverse_x" in axes) == expected
        if expected:
            assert replace(plans[0], reverse_x=False) in plans[:4]


def test_compact_seeds():
    from rtx.autotune.situ_experts import _space

    for c in (384, 512, 640, 1280):
        axes, plans = _space(c, 128, "hidden", panels=(384, 0, 256, 128))
        assert plans[0].down_peaks
        assert all(
            p.adjoint in ("strips", "strips_wide") or not p.packed_gather for p in plans
        )
        assert any(p.packed_gather for p in plans[:8])
        assert any(p.adjoint == "wide_route" for p in plans[:8])
        assert any(not p.down_peaks for p in plans[:8])
        assert all(not p.dw_k128 for p in plans) if c % 256 else "dw_k128" in axes
    assert "down_peaks" not in _space(512, 128, "output")[0]


@gpu
@pytest.mark.parametrize("slots", [128, 384, 16384])
def test_compact_maxima(slots):
    from rtx.experimental_situ_moe import _down_peaks, _weighted_outer

    torch.manual_seed(318)
    x = torch.rand((128, 32), device="cuda", dtype=torch.bfloat16)
    w = torch.rand((512, slots // 16), device="cuda", dtype=torch.bfloat16)
    z = torch.randint(0, 127, (slots, 8), device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    weights = torch.randn(slots + 1, device="cuda")[1:]
    weights[-1] = -3.0
    for zero in (False, True):
        if zero:
            for t in (x, w, weights):
                t.zero_()
        expected = torch.cat(
            [
                x.amax().float().view(1),
                w.amax().float().view(1),
                _weighted_outer(z, weights),
            ]
        )
        assert torch.equal(_down_peaks(x, w, z, weights), expected)


@gpu
@pytest.mark.parametrize("width", [128, 384, 512, 768, 1152])
def test_packed_scale_gather(width):
    from rtx.experimental_situ_moe import _gradient_gather

    q = torch.randint(0, 256, (256, width // 2), device="cuda", dtype=torch.uint8)
    s = torch.randint(
        0, 256, (256, width // 16), device="cuda", dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    ids = torch.randint(-1, 257, (640,), device="cuda", dtype=torch.int32)
    ids[:2] = torch.tensor([-1, 256], device="cuda", dtype=torch.int32)
    ref = _gradient_gather(q, s, ids, True)
    got = _gradient_gather(q, s, ids, True, True)
    for x, y in zip(ref, got, strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def test_paired_space():
    from rtx.autotune.situ_experts import _space

    for c, mb, expected in (
        (512, 5, "wide_route"),
        (512, 18, "paired"),
        (1024, 9, "paired"),
    ):
        axes, plans = _space(
            c, 128, "hidden", rotation_size=16, packed_x_bytes=mb * 2**20
        )
        assert plans[0].adjoint == expected
        assert {"paired", "paired_wide"} <= set(axes["adjoint"])
        assert plans[0].partner_fusion == "both"
        assert {p.partner_fusion for p in plans} == set(axes["partner_fusion"])
        assert any(p.partner_fusion == "none" for p in plans[:3])
        assert all(p.pack_scales or p.partner_fusion == "none" for p in plans)
        assert {"wide_route", "paired", "strips_wide"} <= {
            plan.adjoint for plan in plans[:5]
        }
    for h, route, size in [
        (256, "hidden", 16),
        (128, "hidden", 32),
        (128, "output", 16),
        (128, "hidden", 128),
    ]:
        axes, plans = _space(512, h, route, rotation_size=size)
        assert not {"paired", "paired_wide"}.intersection(axes["adjoint"])
        assert "partner_fusion" not in axes
        assert all(plan.adjoint != "paired" for plan in plans)
    _, plans = _space(2048, 128, "hidden", rotation_size=16, packed_x_bytes=30 * 2**20)
    assert plans[0].partner_fusion == "down"


@gpu
@pytest.mark.parametrize(
    "mode,fusion,panel",
    [
        ("wide_route", "down", 0),
        ("wide_route", "both", 128),
        ("paired", "gate_up", 0),
        ("paired", "both", 128),
    ],
)
def test_partner_fusion(mode, fusion, panel):
    args, ids, inv, dy = case(c=193)
    inv[ids[0, 0], 0] = -1
    dy[::7] = 0
    dy[1, 0] = 512
    state = torch.cuda.get_rng_state()
    route = BalancedRouting(ids, args[-1], inv)
    plan = SiTUExpertSchedule(
        adjoint=mode,
        down_peaks=bool(panel),
        dx_panel=panel,
        reverse_x=bool(panel),
        gu_tile="32x16",
        x_tile="16x8",
        z_tile="16x16",
        down_tile="32x16",
    )

    def run(choice):
        torch.cuda.set_rng_state(state)
        y = situ_eden_routed_experts(
            *args[:3],
            route,
            schedule=replace(plan, partner_fusion=choice),
            route_gradient="hidden",
            rotation_size=16,
        )
        return y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state()

    for a, b in zip(run("none"), run(fusion), strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, b)


@gpu
@pytest.mark.parametrize("kind", ["down_row", "down_native", "gate_up"])
def test_joint_operand_bytes(kind):
    from rtx.experimental_situ_eden import _join, _join_pair

    torch.manual_seed(26)
    experts = 3

    def operand(rows, width, grad_rows):
        q = torch.randint(0, 256, (rows, width // 2), device="cuda", dtype=torch.uint8)
        scales = torch.rand((rows, width // 16), device="cuda").to(torch.float8_e4m3fn)
        signs = torch.rand(128, device="cuda")
        tmp = torch.rand(
            (grad_rows, rows // experts // 16), device="cuda", dtype=torch.bfloat16
        )
        tmp[:2].zero_()
        return [
            q,
            scales,
            torch.ones(1, device="cuda"),
            signs,
            tmp,
            tmp.amax().float().view(1),
            torch.rand_like(tmp, dtype=torch.float32),
        ]

    if kind == "gate_up":
        a = operand(experts * 256, 512, experts * 384)
        b = operand(experts * 384, 512, experts * 256)
        weights = None
        first = "partner_z_gu"
    else:
        a = operand(experts * 384, 128, experts * 512)
        b = operand(experts * 512, 128, 256)
        weights = torch.randn(experts * 384, device="cuda")
        first = "partner_z"
    second = "partner_down" if kind == "down_row" else "partner_z"
    ref = [
        *_join(*a, first, 32, 16, True, experts, weights, rotation_size=16),
        *_join(*b, second, 32, 16, True, experts, rotation_size=16),
    ]
    if weights is not None:
        a.append(weights)
    got = _join_pair(a, b, experts, kind, "32x16", "32x16")
    for x, y in zip(got, ref, strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@gpu
@pytest.mark.parametrize("capacity", [127, 512, 641])
def test_paired_matches_split(capacity):
    args, ids, inv, dy = case(c=capacity)
    inv[ids[0, 0], 0] = -1
    route = BalancedRouting(ids, args[3], inv)
    state = torch.cuda.get_rng_state()

    def run(mode):
        torch.cuda.set_rng_state(state)
        plan = SiTUExpertSchedule(
            adjoint=mode, packed_gather=True, down_peaks=True, dx_panel=128
        )
        y = situ_eden_routed_experts(
            *args[:3], route, schedule=plan, route_gradient="hidden", rotation_size=16
        )
        return y, *torch.autograd.grad(y, args, dy)

    for a, b, c in zip(
        run("paired"), run("strips_wide"), run("paired_wide"), strict=True
    ):
        assert torch.isfinite(a).all() and torch.equal(a, b) and torch.equal(b, c)
    for size in (32, 128):
        with pytest.raises(ValueError, match="paired"):
            situ_eden_routed_experts(
                *args[:3],
                route,
                route_gradient="hidden",
                schedule=SiTUExpertSchedule(adjoint="paired"),
                rotation_size=size,
            )


def test_square_options():
    from rtx.autotune.situ_experts import _space

    opts = {
        "backend": "nvfp4_situ_eden",
        "top_k": 2,
        "shared_hidden_features": 128,
        "autotune": "off",
        "device": "meta",
        "situ_route_gradient": "hidden",
    }
    for h, size, flag in ((256, 16, True), (128, 128, True), (128, 16, 1)):
        with pytest.raises(ValueError, match="square_weights"):
            BalancedMoE(
                256, 4, h, situ_rotation_size=size, situ_square_weights=flag, **opts
            )
    for c in (127, 512, 2048):
        axes, seeds = _space(c, 128, "hidden", rotation_size=16, square_weights=True)
        assert not set(axes).intersection(
            ("partner_fusion", "gu_tile", "down_tile", "pack_scales")
        )
        assert seeds and all(
            s.pack_scales and s.partner_fusion == "none" for s in seeds
        )


def test_routed_scale_and_layout_keys():
    args = {
        "backend": "nvfp4_situ_eden",
        "top_k": 2,
        "shared_hidden_features": 128,
        "autotune": "off",
        "device": "meta",
        "situ_route_gradient": "hidden",
        "situ_rotation_size": 16,
    }
    for square, fixed in ((False, True), (True, 1)):
        with pytest.raises(ValueError, match="situ_fixed_weight_scale"):
            BalancedMoE(
                256,
                4,
                128,
                situ_square_weights=square,
                situ_fixed_weight_scale=fixed,
                **args,
            )
    x = torch.empty((256, 256), device="meta")
    ids = x.new_empty(4, 128)
    inv = x.new_empty(256, 2)
    route = (ids, ids, inv)
    layer = BalancedMoE(256, 4, 128, situ_square_weights=True, **args)
    assert not layer.situ_fixed_weight_scale
    assert layer.situ_shared_rotation_size == 128
    with pytest.raises(ValueError, match="situ_shared_rotation_size"):
        BalancedMoE(256, 4, 128, situ_shared_rotation_size=32, **args)
    key = layer._situ_route_key(x, route, 0)
    assert key == (x.device, 256, 128, 0, "hidden", 16, True)
    layer.situ_fixed_weight_scale = True
    assert (
        len(
            {
                key,
                layer._situ_route_key(x, route, 0),
                layer._situ_route_key(x, route, 2),
                layer._situ_route_key(x, (*route, inv), 0),
                layer._situ_route_key(x, (ids, ids, inv[:, :1]), 0),
            }
        )
        == 5
    )


@gpu
def test_module_scale_reuse_and_refine(tmp_path):
    from rtx.autotune.effort import AutotunePolicy

    def layer(fixed):
        return BalancedMoE(
            256,
            4,
            128,
            top_k=2,
            shared_hidden_features=128,
            backend="nvfp4_situ_eden",
            autotune="off",
            device="cuda",
            situ_route_gradient="hidden",
            situ_rotation_size=16,
            situ_square_weights=True,
            situ_fixed_weight_scale=fixed,
        )

    torch.manual_seed(127)
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    budget = AutotunePolicy.preset("quick", max_trials=1, max_seconds=90)
    log = tmp_path / "observations.jsonl"
    dynamic, fixed = layer(False), layer(True)
    fixed.load_state_dict(dynamic.state_dict())
    state = torch.cuda.get_rng_state()

    def tune(model, policy):
        model.autotune_(x, tuning_policy=policy, output_dir=tmp_path)
        result = model.autotune_experts_(x, tuning_policy=budget, output_dir=tmp_path)
        assert result.evaluated_trials == 0 and result.session_id == "cache"
        assert torch.equal(state, torch.cuda.get_rng_state())
        return result

    a = tune(dynamic, budget)
    b = tune(fixed, budget)
    assert a.context_id != b.context_id
    assert fixed._situ_shared_plans == dynamic._situ_shared_plans
    before = log.read_bytes()
    larger = replace(budget, max_trials=2)
    fresh = layer(True)
    fresh.load_state_dict(fixed.state_dict())
    state = torch.cuda.get_rng_state()
    assert tune(fresh, larger).config == b.config
    assert fresh._situ_shared_plans == fixed._situ_shared_plans
    assert log.read_bytes() == before
    tuned = tune(fresh, replace(larger, cache_behavior="refine"))
    assert len(log.read_bytes().splitlines()) == len(before.splitlines()) + 2

    ids, weights, inv = fresh.router(x.detach())
    route = BalancedRouting(ids, weights.detach().requires_grad_(), inv)
    gu, down = fresh.gate_up.weight, fresh.down.weight
    # VirtualLayer constructs a new packed view on every weight access.
    leaves = (
        x,
        *fresh.gate_up.parameters(),
        *fresh.down.parameters(),
        route.route_weights,
    )
    dy = torch.randn_like(x, dtype=torch.float32)
    state = torch.cuda.get_rng_state()

    def evaluate(fn):
        torch.cuda.set_rng_state(state)
        y = fn()
        grads = torch.autograd.grad(y, leaves, dy)
        return y, *grads, torch.cuda.get_rng_state()

    actual = evaluate(lambda: fresh._situ_routed(x, route, 0))
    expected = evaluate(
        lambda: situ_eden_routed_experts(
            x,
            gu,
            down,
            route,
            schedule=tuned.config,
            route_gradient="hidden",
            rotation_size=16,
            square_weights=True,
            fixed_weight_scale=True,
        )
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual[0], dynamic._situ_routed(x, route, 0))


@gpu
@pytest.mark.parametrize(
    "mode,panel",
    [
        ("wide_route", 0),
        ("paired", 128),
        ("strips_wide", 0),
        ("wide_refine", 128),
        ("strips", 0),
    ],
)
def test_square_oracle(mode, panel):
    args, ids, inv, dy = case()
    route = BalancedRouting(ids, args[-1], inv)
    plan = SiTUExpertSchedule(
        adjoint=mode,
        dx_panel=panel,
        down_peaks=True,
        packed_gather=True,
        z_tile="32x16",
    )
    state = torch.cuda.get_rng_state()
    y = situ_eden_routed_experts(
        *args[:3],
        route,
        schedule=plan,
        route_gradient="hidden",
        rotation_size=16,
        square_weights=True,
    )
    actual = (y, *torch.autograd.grad(y, args, dy))
    torch.cuda.set_rng_state(state)
    ref = reference(args, ids, dy, hidden=True, rotation_size=16, square_weights=True)
    for name, t, r in zip(
        ("out", "dx", "gate_up", "down", "route"), actual, ref, strict=True
    ):
        err = (t.float() - r).norm() / r.norm()
        assert err < 0.025, (name, err)


@gpu
@pytest.mark.parametrize(
    "gate,native,panel",
    [(True, True, 0), (True, True, 128), (False, True, 0), (False, False, 0)],
)
def test_square_transpose(gate, native, panel):
    from rtx.experimental_situ_moe import _square_weights

    e = 3
    m, k = (256, 512) if gate else (384, 128)
    x = torch.randn(e * m, k, device="cuda", dtype=torch.bfloat16)
    outer = x.float().abs().amax().reshape(1) / 1536
    q, s, qt, st = _square_weights(x, outer, e, gate, native, panel)

    def scales(t):
        a, b = t.shape
        return (
            t.view(a // 128, b // 8, 2, 32, 4, 4)
            .permute(0, 4, 3, 1, 2, 5)
            .reshape(a, b)
            .view(torch.uint8)
        )

    def unpack(t):
        return torch.stack((t % 16, t >> 4), -1).flatten(1)

    def check(fwd, bwd):
        if gate:
            fwd = fwd.view(e, 128, 2, k).transpose(1, 2)
        if panel:
            bwd = bwd.view(-1, e, panel, m).transpose(0, 1)
        assert torch.equal(fwd.reshape(e, m, k).mT, bwd.reshape(e, k, m))

    check(unpack(q), unpack(qt))
    backward = scales(st) if native else st.view(torch.uint8)
    check(scales(s).repeat_interleave(16, -1), backward.repeat_interleave(16, -1))


def test_expert_benchmark_pools():
    from benchmarks.compare_situ_experts import H128_TRAINING, SHAPES
    from benchmarks.compare_situ_inference import SHAPES as inference

    def pools(shapes):
        for e, c, k, _, _ in shapes:
            assert e % k == 0
            yield e * c // k

    assert min(pools(SHAPES)) >= 4096
    assert min(pools(H128_TRAINING)) == 4096
    assert 8192 in pools(H128_TRAINING)
    assert any(
        n >= 8192 and shape[1] < 512
        for n, shape in zip(pools(H128_TRAINING), H128_TRAINING, strict=True)
    )
    assert max(pools(inference)) < 4096
    assert any(shape[1] < 128 for shape in inference)


@gpu
@pytest.mark.parametrize("cols", [16, 32])
def test_presigned_token_dw(cols):
    """Moving RHT16 signs before the transpose must preserve even signed zeros."""
    from copy import copy

    from rtx.experimental_situ_moe import _token_dw
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.situ_eden import prepare

    torch.manual_seed(908)
    e, c, d = 3, 384, 256
    g = torch.randn(274, d, device="cuda", dtype=torch.bfloat16)
    g[:, :16] = -0.0
    index = torch.randint(274, (e * c,), device="cuda", dtype=torch.int32)
    index[::13] = -1
    signs = torch.rand(128, device="cuda")
    signs[:3] = signs.new_tensor([0, 0.5, 1])
    got = _token_dw(g, index, signs, e, cols, 16, 16)
    # Use a separate compiler cache entry for the original post-transpose signs.
    op = copy(
        prepare(
            "token_dw", static_width=d, cols=cols, vpl=16, segment=c, rotation_size=16
        )
    )
    assert op.signed_load
    op.signed_load = False
    ref = [torch.empty_like(t) for t in got]
    launch(op, e * c, d, g, signs, *ref, index)
    for x, y in zip(got, ref, strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@gpu
@pytest.mark.parametrize("k,h", [(128, 128), (768, 128), (384, 256)])
def test_grouped_peak_chunks(k, h):
    from rtx.experimental_situ_eden import _peaks

    e, m = 3, 384
    x, gu, down = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((m, k), (2 * h * e, k), (k * e, h))
    ]
    # Maxima on opposite ends of the flattened ranges. Force the row
    # reference by passing a contiguous input with a two-byte offset.
    offset = x.new_empty(x.numel() + 1)[1:].view_as(x).copy_(x)
    for compiled in (False, True):
        gu[0, 0] = -32
        down[-1, -1] = 64
        for a, b in zip(
            _peaks(x, gu, down, 0.5, compiled, e),
            _peaks(offset, gu, down, 0.5, compiled, e),
            strict=True,
        ):
            assert torch.equal(a, b)
        gu.zero_()
        down.zero_()


@gpu
@pytest.mark.parametrize("capacity,adjoint", [(131, "wide_route"), (256, "paired")])
def test_bf16_boundary_cast(capacity, adjoint):
    from rtx.experimental_situ_moe import _routed

    args, ids, inv, dy = case(c=capacity)
    dy = dy.bfloat16()
    dy[::3].zero_()
    shared = torch.randn_like(args[0], requires_grad=True)
    inputs = (*args, shared)
    plan = SiTUExpertSchedule(
        adjoint=adjoint, packed_gather=adjoint == "paired", down_peaks=True
    )

    def layer(x, gate, down, weights, shared_out, graph_cast):
        out = _routed(
            x,
            gate,
            down,
            BalancedRouting(ids, weights, inv),
            schedule=plan,
            route_gradient="hidden",
            square_weights=True,
            rotation_size=16,
            graph_cast=graph_cast,
        )
        return (out + shared_out.float()).bfloat16()

    compiled = torch.compile(
        layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )

    def run(graph_cast):
        torch.cuda.manual_seed(123)
        y = compiled(*inputs, graph_cast)
        return (y, *torch.autograd.grad(y, inputs, dy))

    for a, b in zip(run(False), run(True), strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, b)
