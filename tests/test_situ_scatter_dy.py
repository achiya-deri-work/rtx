"""Direct routing of both gradient payloads and stochastic row scales."""

from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu
from test_situ_experts import case

from rtx.autotune.situ_experts import _space
from rtx.experimental_situ_eden import _prepare
from rtx.experimental_situ_moe import (
    SiTUExpertSchedule,
    _gradient_gather,
    _reuse_pack,
    _routed,
    _row_and_cast,
    _scatter_dy,
    _token_dw,
)

SCHEDULE = SiTUExpertSchedule(
    scatter_input=True,
    grouped_scales=True,
    packed_gather=True,
    down_peaks=True,
    adjoint="paired_wide",
    x_tile="64x64x256",
    z_tile="64x32x128",
    scatter_dy=True,
    dy_tile="64x64x256",
)


def test_legality():
    for updates in (
        {"scatter_input": False, "grouped_scales": False},
        {"scatter_dy": 1},
        {"z_tile": "32x16"},
        {"adjoint": "wide_refine"},
    ):
        with pytest.raises(ValueError, match="scatter_dy"):
            replace(SCHEDULE, **updates).plan(square_weights=True, rotation_size=16)


@gpu
@pytest.mark.parametrize("d,k", [(256, 1), (512, 4), (768, 6), (1024, 8)])
def test_exact_rows_and_scale_words(d, k):
    n = 256
    e = max(2, k)
    m = n * k
    c = m // e

    def random(*shape):
        return torch.rand(*shape, device="cuda")

    def assert_equal(a, b):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    signs = random(128)
    words = torch.randint(256, (m, 64), device="cuda", dtype=torch.uint8)
    sf = random(m, 8).to(torch.float8_e4m3fn)
    dw = random(e * d, c // 16).bfloat16()
    args = [
        words,
        sf,
        random(1),
        signs,
        dw,
        dw.max().float().reshape(1),
        random(*dw.shape),
        random(m),
    ]
    for i, std in enumerate((0, 1e-27, 0.01, 1e13)):
        torch.manual_seed(192 + i)
        inv = torch.randperm(m, device="cuda").view(n, k)
        ids = (inv.flatten().argsort() // k).int()
        g = torch.randn(n * d + 1, device="cuda")[1:].view(n, d).mul_(std)
        g[::16, ::16] = 0
        b, q, t = _row_and_cast(g, signs, 0)
        q2, t2, b2 = _scatter_dy(g, inv)
        assert_equal(t, t2)
        assert_equal(b, b2)
        for got, expected in zip(_scatter_dy(g, inv, True), (q2, t2, b2), strict=True):
            assert_equal(expected, got)
        bf = torch.empty(n * d + 1, device="cuda", dtype=torch.bfloat16)[1:].view(n, d)
        bf.copy_(b)
        expected = _prepare(bf, [signs], "dx", rotation_size=0)
        payload, tmp = _scatter_dy(bf, inv)
        assert_equal(expected[0], q)
        assert_equal(expected[1], tmp)
        assert_equal(q2, payload)
        tile = "64x32x128" if i % 2 else "64x64x256"
        grad = [t, t.max().float().reshape(1), random(*t.shape), random(1)]
        ref = _reuse_pack(args, grad, e, False, True, tile, False)
        got = _reuse_pack(args, [*grad, inv], e, False, True, tile, False)
        row, scales = _gradient_gather(q, ref[4], ids, True, True)
        assert_equal(row, q2)
        for j in range(6):
            assert_equal(scales if j == 4 else ref[j], got[j])


@gpu
@pytest.mark.parametrize("graph_cast,compiled", [(False, False), (True, True)])
def test_autograd(graph_cast, compiled):
    args, ids, inv, dy = case(256)

    def fn(x, g, w, v, plan):
        return _routed(
            x,
            g,
            w,
            (ids, v, inv),
            schedule=plan,
            route_gradient="hidden",
            rotation_size=16,
            square_weights=True,
            graph_cast=graph_cast,
        )

    if compiled:
        fn = torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
    masks = [(0, 1, 2, 3)] if compiled else [(0, 1, 2, 3), (0, 3), (2,), (1, 2), (2, 3)]
    for mask in masks:
        xs = [a.detach().requires_grad_(i in mask) for i, a in enumerate(args)]
        for plan in [
            replace(SCHEDULE, scatter_dy=False, dy_tile="32x16"),
            SCHEDULE,
            replace(SCHEDULE, dy_tile="64x64x128_stripe64"),
            replace(SCHEDULE, adjoint="paired_fma"),
            replace(SCHEDULE, adjoint="paired_stream"),
        ]:
            torch.manual_seed(224)
            y = fn(*xs, plan)
            grads = torch.autograd.grad(y, [xs[j] for j in mask], dy)
            if not plan.scatter_dy:
                state = torch.cuda.get_rng_state()
                ref = (y, *grads)
            else:
                torch.testing.assert_close((y, *grads), ref, rtol=0, atol=0)
                assert torch.equal(state, torch.cuda.get_rng_state())


@pytest.mark.parametrize("eligible", [False, True])
def test_token_space(eligible):
    axes, plans = _space(
        256,
        128,
        "hidden",
        rotation_size=16,
        square_weights=True,
        scatter_eligible=eligible,
        down_panels=(0, 384),
        packed_x_bytes=14 * 2**20,
    )
    assert ("scatter_dy" in axes) == eligible
    assert "64x64x256" in axes["dy_tile"]
    assert any(p.scatter_dy for p in plans[:8]) == eligible
    assert any(not p.scatter_dy and p.dy_tile == "64x64x256" for p in plans[:8])
    assert not plans[0].scatter_dy and plans[0].dy_tile == "32x16"
    for p in plans:
        p.plan(square_weights=True, rotation_size=16)
    axes, plans = _space(
        256, 256, "hidden", rotation_size=16, scatter_eligible=eligible
    )
    assert "scatter_dy" not in axes and "64x64x256" not in axes["dy_tile"]
    with pytest.raises(ValueError, match="token gather"):
        SiTUExpertSchedule(dy_tile="64x64x256").plan(rotation_size=16)


@gpu
@pytest.mark.parametrize("offset", [0, 1, 8])
def test_token_transpose(offset):
    d, n = 384, 257
    g = torch.randn(n * d + offset, device="cuda", dtype=torch.bfloat16)[offset:].view(
        n, d
    )
    ids = torch.randint(n, (4 * 384,), device="cuda", dtype=torch.int32)
    ids[::13] = -1
    ids[1::19] = n
    g[::7] = 0
    args = (g, ids, torch.rand(128, device="cuda"), 4, 32, 16, 16)
    base = _token_dw(*args)
    for striped in (False, True):
        new = _token_dw(*args, True, striped)
        for a, b in zip(base, new, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    with pytest.raises(ValueError, match="stripes"):
        _token_dw(*args, False, True)


@gpu
def test_scatter_opcheck():
    inv = torch.randperm(512, device="cuda").view(128, 4)
    g = torch.randn(128, 256, device="cuda")
    for grad in (g, g.bfloat16()):
        torch.library.opcheck(_scatter_dy, (grad, inv))
    ids = (inv.flatten().argsort() // 4).int()
    for striped in (False, True):
        torch.library.opcheck(
            _token_dw,
            (
                g.bfloat16(),
                ids,
                torch.rand(128, device="cuda"),
                4,
                32,
                16,
                16,
                True,
                striped,
            ),
        )
