"""Independent FP64 MXFP8 reference for the two SiTU controls."""

import pytest
import torch

from benchmarks.compare_situ_mx import inputs, mx_experts
from rtx._moe_reference import _product as mm
from rtx._moe_reference import quantize_decode as quant
from rtx.experimental_mxfp8_glu import saved_situ, saved_situ_experts
from rtx.experimental_situ_moe import situ_eden_routed_experts
from rtx.models.decoder import situ_glu

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def reference(args, ids, inverse, dy):
    x, gu, down, *v = (t.detach() for t in args)
    if ids is None:
        a, gu, down = x[None], gu[None], down[None]
    else:
        a = x[ids]
    p = mm(quant(a), quant(gu))

    def glu(p):
        return situ_glu(*p.chunk(2, -1), 4.0, 25.0)

    h = quant(glu(p))
    out = mm(h, quant(down)).bfloat16()
    if ids is None:
        slot = dy[None]
    else:
        slot = (dy[ids] * v[0][..., None]).bfloat16()
    dh = mm(quant(slot), quant(down.mT)).bfloat16()
    saved = p.bfloat16().float().requires_grad_()
    dp = torch.autograd.grad(glu(saved), saved, dh)[0].bfloat16()
    dx = mm(quant(dp), quant(gu.mT)).bfloat16()
    dg = mm(quant(dp.mT), quant(a.mT)).bfloat16()
    dd = mm(quant(slot.mT), quant(h.mT)).bfloat16()
    if ids is None:
        return out[0], dx[0], dg[0], dd[0]
    dv = (dy[ids] * out.float()).sum(-1)
    y = (out.float() * v[0][..., None]).flatten(0, 1)[inverse].sum(1)
    return y, dx.flatten(0, 1)[inverse].float().sum(1).bfloat16(), dg, dd, dv


@pytest.mark.parametrize("shape", [(2048, 384, 640), (4, 128, 2, 256, 128)])
def test_situ_mx(shape):
    args, ids, inv, dy = inputs(shape)
    if ids is None:
        fn = saved_situ
    else:
        config = mx_experts(1)

        def fn(x, g, w, v):
            return saved_situ_experts(x, g, w, (ids, v, inv), config=config)

    compiled = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for i in range(2):
        if i:
            with torch.no_grad():
                args[0].normal_(std=2)
                dy.normal_()
        expected = reference(args, ids, inv, dy)
        eager = fn(*args)
        want = eager, *torch.autograd.grad(eager, args, dy)
        y = compiled(*args)
        actual = y, *torch.autograd.grad(y, args, dy)
        for a, b, c in zip(actual, want, expected, strict=True):
            assert torch.equal(a, b)
            error = (a.float() - c.float()).norm() / c.float().norm()
            assert error < 0.01, error


def test_fixed_outer():
    args, ids, inv, dy = inputs((4, 128, 2, 256, 128))
    with torch.no_grad():
        for w in args[1:3]:
            w.view(-1)[0] = 1.5  # 1.5/1536 == 2**-10

    def fn(x, g, w, v, fixed):
        return situ_eden_routed_experts(
            x,
            g,
            w,
            (ids, v, inv),
            route_gradient="hidden",
            rotation_size=16,
            square_weights=True,
            fixed_weight_scale=fixed,
        )

    for run in (
        fn,
        torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        ),
    ):
        pairs = []
        for flag in (False, True):
            torch.manual_seed(253)
            y = run(*args, flag)
            pairs.append((y, *torch.autograd.grad(y, args, dy)))
        for a, b in zip(*pairs, strict=True):
            assert torch.equal(a, b)
    with pytest.raises(ValueError, match="square"):
        situ_eden_routed_experts(
            *args[:3], (ids, args[3], inv), fixed_weight_scale=True
        )


@pytest.mark.parametrize("k,width", [(4, 512), (6, 768), (8, 1024)])
def test_balanced_scatter(k, width):
    from rtx.experimental_situ_eden import _peaks, _prepare
    from rtx.experimental_situ_moe import _gather, _scatter

    (x, gu, w, _), ids, inv, _ = inputs((2 * k, 128, k, width, 128))
    with torch.no_grad():
        x[::5].zero_()
        r, _, f = _peaks(x, gu.flatten(0, 1), w.flatten(0, 1), 0.5, True, len(gu))
        for a in (x, x.new_empty(x.numel() + 1)[1:].view_as(x).copy_(x)):
            q, s = _prepare(a, [f[:1], r], "linear_input_row")
            expected = _gather(q, s, r, ids, inv)
            actual = _scatter(a, f[:1], r, inv)
            for u, v in zip(actual, expected, strict=True):
                assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))


def test_balanced_scatter_training():
    from rtx.experimental_situ_moe import SiTUExpertSchedule

    args, ids, inv, dy = inputs((8, 128, 4, 512, 128))

    def fn(x, g, w, v, scatter, weights_first, grouped):
        return situ_eden_routed_experts(
            x,
            g,
            w,
            (ids, v, inv),
            route_gradient="hidden",
            schedule=SiTUExpertSchedule(
                scatter_input=scatter,
                weights_first=weights_first,
                grouped_scales=grouped,
            ),
            rotation_size=16,
            square_weights=True,
        )

    compiled = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for i in range(2):
        with torch.no_grad():
            args[0].normal_(std=1 + i)
        results = []
        for flag, first, grouped in (
            (False, False, False),
            (True, False, False),
            (True, True, False),
            (True, False, True),
            (True, True, True),
        ):
            torch.manual_seed(31 + i)
            y = compiled(*args, flag, first, grouped)
            results.append((y, *torch.autograd.grad(y, args, dy)))
        for expected, *others in zip(*results, strict=True):
            assert all(torch.equal(expected, t) for t in others)
    with pytest.raises(ValueError, match="grouped_scales"):
        SiTUExpertSchedule(grouped_scales=True).plan()
    with pytest.raises(ValueError, match="weights_first"):
        SiTUExpertSchedule(weights_first=True).plan()
    with pytest.raises(ValueError, match="full balanced"):
        situ_eden_routed_experts(
            *args[:3],
            (ids, args[3], inv),
            schedule=SiTUExpertSchedule(scatter_input=True),
        )


def test_scatter_first_hit(tmp_path):
    from rtx.autotune.situ_experts import tune_situ_experts

    x, ids, inv, _ = inputs((8, 128, 4, 512, 128))
    kw = {
        "route_gradient": "hidden",
        "rotation_size": 16,
        "square_weights": True,
        "output_dir": tmp_path,
        "max_trials": 2,
    }
    result = tune_situ_experts(*x[:3], (ids, x[3], inv), **kw)
    assert result.evaluated_trials == 2
    import json

    entries = [
        json.loads(line)
        for line in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    assert {
        entry["config"]["scatter_input"]
        for entry in entries
        if entry["outcome"]["median_ms"] is not None
    } == {True, False}
    again = tune_situ_experts(*x[:3], (ids, x[3], inv), **kw)
    assert again.session_id == "cache" and again.config == result.config


@pytest.mark.parametrize(
    "width,panel,dx,scatter", [(512, 128, 0, False), (768, 384, 256, True)]
)
def test_down_panel(width, panel, dx, scatter):
    from rtx.experimental_situ_moe import SiTUExpertSchedule

    args, ids, inv, dy = inputs((8, 128, 4, width, 128))

    def fn(x, gu, w, v, p):
        return situ_eden_routed_experts(
            x,
            gu,
            w,
            (ids, v, inv),
            route_gradient="hidden",
            schedule=SiTUExpertSchedule(
                down_panel=p, dx_panel=dx, scatter_input=scatter
            ),
            rotation_size=16,
            square_weights=True,
            fixed_weight_scale=scatter,
        )

    compiled = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for i in range(2):
        with torch.no_grad():
            args[0].normal_(std=1 + i)
            args[2].normal_(std=0.04)
        results = []
        for p in (0, panel):
            torch.manual_seed(71 + i)
            y = compiled(*args, p)
            assert y.dtype == torch.float32
            results.append((y, *torch.autograd.grad(y, args, dy)))
        for a, b in zip(*results, strict=True):
            assert torch.equal(a, b)
    for bad in (-1, 64, True, width + 128):
        with pytest.raises(ValueError, match="down panel"):
            fn(*args, bad)


def test_down_panel_search():
    from rtx.autotune.situ_experts import _space

    for scatter in (False, True):
        axes, plans = _space(
            1024,
            128,
            "hidden",
            rotation_size=16,
            square_weights=True,
            scatter_eligible=scatter,
            panels=(256, 0, 512, 128),
            down_panels=(256, 0, 512, 128),
        )
        assert plans[0].down_panel == 256
        assert plans[1 + int(scatter)].down_panel == 0
        assert (
            {p.down_panel for p in plans}
            == set(axes["down_panel"])
            == {0, 128, 256, 512}
        )
        assert {p.scatter_input for p in plans} == {False, scatter}
        assert {p.grouped_scales for p in plans} == {False, scatter}
        assert all(not p.grouped_scales or p.scatter_input for p in plans)
        assert {p.weights_first for p in plans} == {False, scatter}
        assert all(not p.weights_first or p.scatter_input for p in plans)
        if scatter:
            assert plans[1 + len(axes["down_panel"])].weights_first
