"""H128 training weight lifetime and exact replay across optimizer updates."""

from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_situ_mx import inputs, mx_experts
from benchmarks.compare_situ_step import dynamic
from rtx.experimental_situ_step import SiTUExpertSchedule, SiTUExpertStep

SHAPE = (8, 128, 4, 512, 128)
NV = SiTUExpertSchedule(
    adjoint="paired_wide",
    dx_panel=256,
    down_panel=256,
    scatter_input=True,
    weights_first=True,
    packed_gather=True,
)


@gpu
def test_step_guards():
    (x, gu, down, v), ids, inv, _ = inputs(SHAPE)
    with pytest.raises(ValueError, match="panel"):
        SiTUExpertStep(gu, down, schedule=replace(NV, dx_panel=384))
    with pytest.raises(ValueError, match="MXFP8"):
        SiTUExpertStep(
            gu,
            down,
            schedule=replace(
                mx_experts(1), save_expert_output=False, fuse_saved_route=False
            ),
        )
    with pytest.raises(TypeError, match="SiTUExpertSchedule"):
        SiTUExpertStep(gu, down, schedule=None)
    step = SiTUExpertStep(gu, down, schedule=NV)
    with pytest.raises(RuntimeError, match="window"):
        step(x, (ids, v, inv))
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference"), step:
        pass
    with step:
        with pytest.raises(RuntimeError, match="already active"), step:
            pass
        with pytest.raises(ValueError, match="balanced"):
            step(x, (ids, v))
    for bank in (gu, down):
        with (
            torch.no_grad(),
            pytest.raises(RuntimeError, match="weights changed"),
            step,
        ):
            bank.add_(0.001)
        assert step.packed_bytes == 0
    with pytest.raises(ZeroDivisionError), step:
        raise ZeroDivisionError
    with step:
        assert step.packed_bytes > 0


@gpu
@pytest.mark.parametrize("arm", ["nv", "mx"])
@pytest.mark.parametrize("compile_fn", [False, True])
def test_accumulation(arm, compile_fn):
    (x, gu, down, v), ids, inv, dy = inputs(SHAPE)
    plan = NV if arm == "nv" else mx_experts(1)
    step = SiTUExpertStep(gu, down, schedule=plan)
    opt = torch.optim.AdamW([gu, down], lr=0.001)
    routes = [(ids, v, inv), ((ids + 1) % len(x), v, inv.roll(1, 0))]

    def ref(x, route):
        return dynamic(arm, plan, x, gu, down, route)

    def actual(x, route):
        return step(x, route)

    def evaluate(fn):
        torch.manual_seed(923)
        opt.zero_grad(set_to_none=True)
        x.grad = v.grad = None
        a, b = fn(x, routes[0]), fn(-x, routes[1])
        b.backward(dy)
        a.backward(-dy)
        return a, b, gu.grad, down.grad, x.grad, v.grad, torch.cuda.get_rng_state()

    if compile_fn:
        opts = {
            "fullgraph": True,
            "dynamic": False,
            "options": {"triton.cudagraphs": False},
        }
        ref = torch.compile(ref, **opts)
        actual = torch.compile(actual, **opts)
    for _ in range(3):
        expected = evaluate(ref)
        with step:
            result = evaluate(actual)
        for a, b in zip(expected, result, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert step.packed_bytes == 0
        opt.step()


@gpu
@pytest.mark.parametrize("arm", ["nv", "mx"])
def test_step_varying_capacity_and_frozen_weights(arm):
    (_, gu, down, _), *_ = inputs(SHAPE)
    gu.requires_grad_(False)
    down.requires_grad_(False)
    plan = (
        SiTUExpertSchedule(adjoint="paired_wide")
        if arm == "nv"
        else replace(mx_experts(1), fuse_saved_route=False)
    )
    with SiTUExpertStep(gu, down, schedule=plan) as step:
        for capacity in (128, 256):
            (x, _, _, v), ids, inv, dy = inputs((8, capacity, 4, 512, 128))
            route = (ids, v, inv)
            torch.manual_seed(755)
            y = dynamic(arm, plan, x, gu, down, route)
            expected = torch.autograd.grad(y, (x, v), dy)
            torch.manual_seed(755)
            out = step(x, route)
            actual = torch.autograd.grad(out, (x, v), dy)
            torch.testing.assert_close((out, *actual), (y, *expected), atol=0, rtol=0)


@gpu
def test_step_weight_scan():
    from benchmarks.probe_situ_weight_scan import weight_scan
    from rtx.experimental_situ_eden import _peaks

    e, d = 8, 512
    g = torch.zeros(256 * e, d, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(e * d, 128, device="cuda", dtype=torch.bfloat16)
    for a, b in (
        (-0.0, 0.0),
        (1e-35, -1e-30),
        (-50.0, 5.0),
        (float("inf"), -1.0),
        (0.0, float("nan")),
    ):
        g[-1, -1], w[0, 0] = a, b
        f = _peaks(g.new_zeros(128, d), g, w, 0.5, True, e)[2]
        torch.testing.assert_close(
            weight_scan(g, w, 8), f[1::2], equal_nan=True, atol=0, rtol=0
        )


@gpu
@pytest.mark.parametrize("rounds", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("peaks", [True, False])
def test_master_cast_bits(rounds, peaks):
    from rtx.experimental_situ_step import _cast_weights_, _weight_factors

    # Use the minimum legal shape including the four-partial reduction limit.
    a = torch.empty(1, 256, 128, dtype=torch.bfloat16, device="cuda")
    b = torch.empty(1, 128, 128, dtype=torch.bfloat16, device="cuda")
    g, w = (
        torch.randn_like(a, dtype=torch.float32),
        torch.randn_like(b, dtype=torch.float32),
    )
    for lo, hi in (
        (-0.0, 0.0),
        (1.00390625, -1.01171875),
        (1e-36, -1e-32),
        (311.2, -333.3),
        (float("inf"), float("nan")),
    ):
        g.zero_()
        w.zero_()
        g.flatten()[0], w.flatten()[-1] = lo, hi
        outer = _cast_weights_(a, b, g, w, peaks, rounds)
        for u, v in ((a, g), (b, w)):
            torch.testing.assert_close(u, v.bfloat16(), atol=0, rtol=0, equal_nan=True)
        if peaks:
            torch.testing.assert_close(
                outer, _weight_factors(a, b), rtol=0, atol=0, equal_nan=True
            )
        else:
            assert outer.numel() == 0


@gpu
def test_master_cast_contract():
    from rtx.experimental_situ_step import _cast_weights_

    (_, gu, down, _), *_ = inputs(SHAPE)
    gu, down = gu.detach(), down.detach()
    g, w = gu.float(), down.float()
    torch.library.opcheck(_cast_weights_, (gu, down, g, w, True, 4))
    step = SiTUExpertStep(gu, down, schedule=NV)
    with pytest.raises(ValueError, match="FP32"), step.from_masters(g, down):
        pass
    with (
        pytest.raises(ValueError, match="disjoint"),
        step.from_masters(g, g.flatten()[: w.numel()].view_as(w)),
    ):
        pass
    with pytest.raises(ValueError, match="rounds"), step.from_masters(g, w, rounds=3):
        pass
    # Contiguous master view at a four-byte offset must use safe loads.
    offset = g.new_empty(g.numel() + 1)[1:].view_as(g).normal_()
    with step.from_masters(offset, w):
        assert torch.equal(gu, offset.bfloat16())
        with (
            pytest.raises(RuntimeError, match="already active"),
            step.from_masters(g, w),
        ):
            pass
    assert step.packed_bytes == 0


@gpu
@pytest.mark.parametrize("arm", ["nv", "mx"])
def test_graph_master_cast(arm):
    (x, gu, down, v), ids, inv, dy = inputs(SHAPE)
    route = ids, v, inv
    plan = NV if arm == "nv" else mx_experts(1)
    step = SiTUExpertStep(gu, down, schedule=plan)
    masters = [t.detach().float() for t in (gu, down)]

    def capture():
        with step.from_masters(*masters):
            y = step(x, route)
            return y, *torch.autograd.grad(y, (x, gu, down, v), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        capture()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = capture()
        for seed in (220, 221):
            with torch.no_grad():
                for t in masters:
                    t.normal_(std=0.02)
            torch.manual_seed(seed)
            graph.replay()
            for t, m in zip((gu, down), masters, strict=True):
                assert torch.equal(t, m.bfloat16())
            torch.manual_seed(seed)
            y = dynamic(arm, plan, x, gu, down, route)
            expected = (y, *torch.autograd.grad(y, (x, gu, down, v), dy))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
