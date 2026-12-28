"""Packed expert schedules must preserve both rotations and stochastic draws."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rtx.experimental_situ_eden import _dual_gradient, _hidden_panel_rows, _prepare
from rtx.experimental_situ_moe import SHARED_SCHEDULE
from rtx.optim._experts import Pair
from rtx.optim._tuning import _choices, _phase

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_packed_h256_choices():
    gu = torch.empty(8, 512, 512, device="meta")
    down = torch.empty(8, 512, 256, device="meta")
    pair = Pair(gu, down, "eden_experts")
    pair.configure(
        SimpleNamespace(
            situ_rotation_size=16, situ_fixed_weight_scale=False,
            situ_square_weights=False, situ_route_gradient="hidden",
        )
    )
    seed = pair.delayed_plan()
    shape = (1024, True, 3, 512, 4)
    assert all(p.adjoint != "paired_wide" for p in _choices(pair, seed, shape))
    pair.delayed = True
    options = list(_choices(pair, seed, shape))
    assert options[0] == seed
    assert {p.half_panel for p in options[:8] if p.adjoint == "paired_wide"} == {False, True}
    assert _phase(pair, replace(seed, adjoint="paired_wide"), seed) == "backward"
    assert not any(p.half_panel for p in _choices(pair, seed, (*shape[:-1], 32)))


@pytest.mark.parametrize("capacity,banks", [(512, 20), (1024, 20), (1536, 10), (2048, 10)])
def test_directional_panel_search(capacity, banks):
    pair = Pair(
        torch.empty(100, 512, 1024, device="meta"),
        torch.empty(100, 1024, 256, device="meta"),
        "eden_experts",
    )
    pair.delayed = pair.save_tokens = True
    seed = pair.delayed_plan()
    shape = (25 * capacity, True, 3, capacity, 4)
    choices = list(_choices(pair, seed, shape))
    assert choices[0] == seed
    assert _hidden_panel_rows(100 * capacity, 256, 1024, 100) == banks * capacity
    for adjoint in ("paired_wide", "paired_panel"):
        for tile in ("32x16", "64x64x256"):
            option = replace(
                seed, adjoint=adjoint, half_panel=True, dy_tile="64x64x128_stripe64", x_tile=tile
            )
            assert option in choices[:5]
            if option != choices[1]:
                assert _phase(pair, option, choices[1]) == "backward"
    for other in [(19200, True, 3, 768, 4), (*shape[:-1], 32)]:
        assert all(p.adjoint != "paired_panel" for p in _choices(pair, seed, other))


@gpu
def test_directional_panel_gradients():
    from benchmarks.packed_h256 import make, sample

    args, ids, inv, dy = sample(100, 512, 4, 1024, 256)
    unit = make(args, "dual")
    unit.save_tokens = True
    for p, bank in unit.group.writers:
        bank.encode(p.detach())
    parent = replace(unit.plan, adjoint="paired_wide", half_panel=True, dy_tile="64x64x128_stripe64")

    def run(plan):
        torch.manual_seed(89)
        y = unit._routed(args[0], plan, (ids, args[-1], inv))
        return y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state()

    expected = run(parent)
    for plan in (
        replace(parent, adjoint="paired_panel"),
        replace(parent, x_tile="64x64x256"),
        replace(parent, adjoint="paired_panel", x_tile="64x64x256"),
    ):
        assert all(torch.equal(a, b) for a, b in zip(expected, run(plan), strict=True))


@pytest.mark.parametrize("rotation,grad,eligible", [(16, True, False), (128, False, False), (128, True, True)])
def test_shared_tuning(rotation, grad, eligible):
    unit = SimpleNamespace(kind="dense_eden", rotation=rotation)
    plans = list(_choices(unit, SHARED_SCHEDULE, (51200, grad)))
    candidates = [p for p in plans if hasattr(p, "rht128_threads")]
    assert {p.rht128_threads for p in candidates} == ({256, 512} if eligible else set())
    assert plans[0] == SHARED_SCHEDULE
    assert all(_phase(unit, p, SHARED_SCHEDULE) == "backward" for p in candidates)


@gpu
@pytest.mark.parametrize("m,k", [(128, 128), (512, 768), (1024, 1024)])
def test_dual128_bytes(m, k):
    torch.manual_seed(1709)
    for shift in (0, 1):
        signs = torch.rand(256 + shift, device="cuda")[shift:]
        sx, sw = signs.chunk(2)
        g = torch.randn(m * k + shift, device="cuda", dtype=torch.bfloat16)[shift:].view(m, k)
        g[::11] = 0
        g[:, ::17] *= 128
        g[::7] *= 2**-14
        expected = (*_prepare(g, [sx], "dx"), *_prepare(g, [sw], "dw", 16, 16))
        for threads in (256, 512):
            got = _dual_gradient(g, sx, sw, threads)
            for a, b in zip(expected, got, strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
@pytest.mark.parametrize("tokens,half", [(False, False), (True, True)])
def test_directional_paired_gradients(tokens, half):
    from benchmarks.packed_h256 import make, sample

    args, ids, inv, dy = sample(8, 256, 4, 512, 256)
    unit = make(args, "dual")
    unit.save_tokens = tokens
    plan = replace(unit.plan, half_panel=half)

    def run(p, seed):
        torch.manual_seed(seed)
        y = unit._routed(args[0], p, (ids, args[-1], inv))
        return y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state()

    for seed in (89, 172):
        expected = run(plan, seed)
        for mode in ("paired", "paired_wide"):
            got = run(replace(plan, adjoint=mode), seed)
            for a, b in zip(expected, got, strict=True):
                assert torch.equal(a, b)


@gpu
@pytest.mark.parametrize("saved", ["slot", "token"])
def test_share_input_different_rotations(saved):
    import rtx

    torch.manual_seed(812)
    model = rtx.BalancedMoE(
        512, 8, 256, top_k=4, shared_hidden_features=256,
        backend="nvfp4_situ_eden", situ_rotation_size=16, situ_route_gradient="hidden",
        situ_shared_rotation_size=128, autotune="off", device="cuda", dtype=torch.bfloat16,
    )
    opt = rtx.optim.Muon(model, weight_storage="nvfp4", autotune="off")
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    unit = model._rtx_routed
    route = model.router(x)
    assert unit.joint(x, route) is None
    opt.enable_delayed_experts_(saved_input=saved)
    unit.plan = replace(unit.plan, adjoint="paired_wide", half_panel=True)

    def trial(policy, forward):
        unit.joint.policy = policy
        torch.manual_seed(114)
        y = forward(x)
        return y, *torch.autograd.grad(y, (x, *opt._slots), dy), torch.cuda.get_rng_state()

    forwards = [model]
    if saved == "token":
        forwards.append(torch.compile(model, fullgraph=True))
    for forward in forwards:
        ref = trial("separate", forward)
        out = trial("shared", forward)
        for a, b in zip(ref, out, strict=True):
            assert torch.equal(a, b)


def test_shared_search_keeps_draw_policy():
    from rtx.optim._shared import forward_plan

    unit = SimpleNamespace(kind="dense_eden", rotation=128)
    for seed in (SHARED_SCHEDULE, forward_plan(SHARED_SCHEDULE)):
        choices = list(_choices(unit, seed, (51200, True)))
        early = getattr(seed, "prepare_dw", False)
        assert all(getattr(p, "prepare_dw", False) == early for p in choices)
        assert {getattr(p, "overlap_gu", False) for p in choices} == {False, True}
        assert {getattr(p, "overlap_down", False) for p in choices} == {False, True}


@gpu
@pytest.mark.parametrize("m,d,h", [(512, 512, 256), (2048, 1024, 256), (385, 768, 128)])
def test_shared_backward_matched_draws(m, d, h, monkeypatch):
    from rtx.optim._shared import forward_plan

    torch.manual_seed(881)

    def bf(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    x, gate, down = bf(m, d), bf(2 * h, d), bf(d, h)
    pair = Pair(gate, down, "dense_eden", 128)
    pair.data = pair.pack(gate.detach(), down.detach())
    dy = torch.randn_like(x)
    edges = (x, gate, down)
    seed = replace(SHARED_SCHEDULE, gu_dw_tile="64x128", down_dw_tile="64x128")
    early = forward_plan(seed)
    n = ((m + 127) // 128 * 128) * (d + 2 * h) // 8
    draws = torch.rand(512 + n, device=x.device)

    def run(p, *parts):
        # The new policy samples the same four sign vectors earlier. Supply
        # identical signs and uniforms to compare every resulting gradient.
        iterator = iter(parts)

        def fixed(size, **kw):
            value = next(iterator)
            assert value.numel() == size
            return value

        with monkeypatch.context() as patch:
            patch.setattr(torch, "rand", fixed)
            y = pair._dense(x, p, None)
            got = (y, *torch.autograd.grad(y, edges, dy))
            assert next(iterator, None) is None
        return got

    expected = run(seed, draws)
    for p in (
        early,
        replace(early, overlap_gu=False, overlap_down=False),
        replace(early, overlap_save=True, x_tile="32x16", z_tile="32x16"),
        replace(early, prepare_dw=False),
    ):
        parts = draws.split((512, n)) if p.prepare_dw else (draws,)
        for ref, actual in zip(expected, run(p, *parts), strict=True):
            assert torch.equal(ref, actual)
    state = torch.cuda.get_rng_state()
    with torch.no_grad():
        assert torch.equal(pair._dense(x, early, None), expected[0])
    assert torch.equal(state, torch.cuda.get_rng_state())
    partial = pair._dense(x.detach(), early, None)
    assert all(g.isfinite().all() for g in torch.autograd.grad(partial, (gate, down), dy))


@gpu
def test_shared_forward_policy():
    import rtx

    model = rtx.BalancedMoE(
        512, 8, 256, top_k=4, shared_hidden_features=256,
        backend="nvfp4_situ_eden", situ_rotation_size=16, situ_route_gradient="hidden",
        situ_shared_rotation_size=128, autotune="off", device="cuda", dtype=torch.bfloat16,
    )
    opt = rtx.optim.Muon(model, weight_storage="nvfp4", autotune="off")
    with pytest.raises(ValueError, match="shared_dw"):
        opt.enable_delayed_experts_(shared_dw="unknown")
    with pytest.raises(ValueError, match="D1024"):
        opt.enable_delayed_experts_(shared_input="row")
    opt.enable_delayed_experts_(shared_dw="forward", saved_input="token")
    assert model.shared_gate_up[0]._rtx_shared.plan.prepare_dw
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.compile(model, fullgraph=True)(x)
    y.backward(torch.randn_like(y))
    assert all(p.grad is not None and p.grad.isfinite().all() for p in (x, *opt._slots))
    opt.step()
    assert opt.expert_repairs == 0


@gpu
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("m", [8192, 8320, 51200])
def test_paired_input_peaks(compiled, m):
    from rtx._frozen_situ import _input_factors
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.situ_eden_peaks import Peaks

    d = 1024
    x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
    outer = torch.rand(2, device="cuda")
    x[::13] = 0
    x[1::7] *= 2**-16
    x[0, -1] = -(2**13)
    x[-1, 0] = 2**14
    r, f = outer.new_empty(m), outer.new_empty(4)
    control = Peaks(d, 128, d, 0.5, compiled, True, fixed_weight_scale=True, frozen=True)
    for values in (x, x.flip(0), torch.zeros_like(x)):
        launch(control, m, d, values, values, values, r, outer, torch.empty_like(r), f)
        actual, factors = _input_factors(values, outer, compiled)
        assert torch.equal(actual, r)
        assert torch.equal(factors, f)


def test_row_schedule_choices():
    from rtx.optim._shared_row import RowPlan

    unit = SimpleNamespace(kind="dense_eden")
    base = RowPlan()
    choices = list(_choices(unit, base, (51200, True)))
    assert choices[0] == base
    assert {p.chunks for p in choices} == {1, 2, 4, 5}
    assert {p.transpose_cols for p in choices} == {32, 64}
    for plan in choices[1:]:
        backward = (plan.transpose_cols, plan.rht128_threads) != (32, 256)
        assert _phase(unit, plan, base) == ("backward" if backward else "forward")


@gpu
def test_shared_row_draws(monkeypatch):
    """Compare both seeded transposes against ordinary joins with CPU Philox draws."""
    from benchmarks.reference_ms_eden_rng import philox4x32
    from rtx.optim._shared import forward_plan, shared_backward
    from rtx.optim._shared_row import RowPlan, _forward

    torch.manual_seed(419)
    m = 1024
    x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
    x[::21] = 0
    x[1::13] *= 2**-10
    x[2, -1] = 128
    x.requires_grad_()
    gate = (torch.randn(512, 1024, device="cuda") * 0.02).bfloat16().requires_grad_()
    down = (torch.randn(1024, 256, device="cuda") * 0.02).bfloat16().requires_grad_()
    pair = Pair(gate, down, "dense_eden", 128)
    pair.data = pair.pack(gate.detach(), down.detach())
    dy = torch.randn_like(x)
    y, r, f, pre, q, s, z, sz = _forward(x.detach(), list(pair.data), 2, "pairs", True, 8)
    peak = x.detach().float().abs().amax(dim=1)
    torch.testing.assert_close(r, torch.maximum(peak.clamp_min(2**-12).sqrt(), peak / 3))
    assert f[0] == 1 / 512 and f[2] == 1 / 16
    assert (peak / r).max() <= 3.000001
    key = (239, 2314)
    seed = torch.tensor(key, device="cuda", dtype=torch.int32)
    signs = torch.rand(512, device="cuda")
    draws = [signs]
    for axis, width in enumerate((1024, 1024, 512, 512)):
        values = [
            (word >> 8) * 2**-24
            for packet in range(m * width // 64)
            for word in philox4x32((packet, axis, 0, 0), key)
        ]
        draws.append(torch.tensor(values, device="cuda"))
    uniforms = torch.cat(draws)
    _, b, sb, v, sv = pair.data
    ref = replace(
        forward_plan(SHARED_SCHEDULE), prepare_dw=False,
        down_dw_tile="128x128_split8", gu_dw_tile="128x128_split4",
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch, "rand", lambda *a, **kw: uniforms)
        expected = shared_backward(
            ref, dy, r, pre, (q, s, f[:1]), (b, sb, f[1:2]),
            (v, sv, f[3:]), (z, sz, f[2:3]),
        )
    for plan in (RowPlan(), RowPlan(chunks=1, transpose_cols=64, rht128_threads=512)):
        with monkeypatch.context() as patch:
            patch.setattr(torch, "rand", lambda *a, **kw: signs)
            patch.setattr(torch, "randint", lambda *a, **kw: seed)
            out = pair._dense(x, plan, None)
            grads = torch.autograd.grad(out, (x, gate, down), dy)
        for got, want in zip((out, *grads), (y, *expected), strict=True):
            assert torch.equal(got, want)


@gpu
def test_shared_row_policy():
    import rtx

    model = rtx.BalancedMoE(
        1024, 8, 256, top_k=4, shared_hidden_features=256,
        backend="nvfp4_situ_eden", situ_rotation_size=16, situ_route_gradient="hidden",
        situ_shared_rotation_size=128, autotune="off", device="cuda", dtype=torch.bfloat16,
    )
    opt = rtx.optim.Muon(model, weight_storage="nvfp4", autotune="off")
    with pytest.raises(ValueError, match="shared_dw"):
        opt.enable_delayed_experts_(shared_dw="forward", shared_input="row")
    opt.enable_delayed_experts_(shared_input="row", saved_input="token")
    layer = model.shared_gate_up[0]._rtx_shared
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    state = torch.cuda.get_rng_state()
    with torch.no_grad():
        assert layer(x[:385]).equal(layer(x)[:385])
    assert state.equal(torch.cuda.get_rng_state())
    partial = layer(x[:385])
    grads = torch.autograd.grad(partial.sum(), (x, *layer.pair.edges))
    assert all(g.isfinite().all() for g in grads)
    assert torch.count_nonzero(grads[0][385:]) == 0
    y = torch.compile(model, fullgraph=True)(x)
    y.backward(torch.randn_like(y))
    assert all(p.grad is not None and p.grad.isfinite().all() for p in (x, *opt._slots))
    opt.step()
    assert opt.expert_repairs == 0
