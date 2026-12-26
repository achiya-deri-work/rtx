"""Row-scaled routed H256 projection panels preserve the hidden route adjoint."""

from dataclasses import replace

import pytest
import torch

from benchmarks.compare_situ_mx import inputs
from rtx.autotune.situ_experts import _space
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize("scatter", [True, False])
def test_row_space(scatter):
    kw = {
        "panels": (384, 0, 256, 128),
        "down_panels": (256, 384, 0, 128),
        "rotation_size": 16,
        "scatter_eligible": scatter,
    }
    axes, plans = _space(1024, 256, "hidden", **kw)
    assert plans[0].down_panel == 0 and not plans[0].scatter_input
    assert {p.down_panel for p in plans[:8]} == set(axes["down_panel"])
    assert {p.gate for p in plans[1:3]} == {"pingpong", "tma"}
    assert all(
        p.down_panel == 256
        and p.grouped_scales == scatter
        and p.weights_first == scatter
        for p in plans[1:3]
    )
    assert all(
        not (p.weights_first or p.grouped_scales) or p.scatter_input for p in plans
    )
    for h, r in ((256, "output"), (128, "hidden")):
        assert "down_panel" not in _space(1024, h, r, **kw)[0]


@gpu
@pytest.mark.parametrize("scatter,first", [(False, False), (True, False), (True, True)])
def test_row_replay(scatter, first):
    args, ids, inv, dy = inputs((8, 128, 4, 512, 256))
    initial = SiTUExpertSchedule(adjoint="wide_route", dx_panel=128)
    changed = replace(
        initial,
        down_panel=256,
        scatter_input=scatter,
        weights_first=first,
        grouped_scales=scatter,
    )

    def fn(x, g, w, v, p):
        return situ_eden_routed_experts(
            x,
            g,
            w,
            (ids, v, inv),
            schedule=p,
            route_gradient="hidden",
            rotation_size=16,
        )

    compiled = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for use in (fn, compiled):
        for i, p in enumerate((initial, changed)):
            torch.manual_seed(17)
            y = use(*args, p)
            values = (y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state())
            if i == 0:
                expected = values
            else:
                for a, b in zip(expected, values, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
    def get(plan, xs, partial):
        torch.manual_seed(14)
        return torch.autograd.grad(fn(*xs, plan), xs[partial], dy)[0]

    for partial in (0, 2, 3):
        xs = [t.detach().requires_grad_(i == partial) for i, t in enumerate(args)]
        assert torch.equal(get(initial, xs, partial), get(changed, xs, partial))
    for mode, r in (("output", 16), ("hidden", 128)):
        with pytest.raises(ValueError):
            situ_eden_routed_experts(
                *args[:3],
                (ids, args[3], inv),
                schedule=changed,
                route_gradient=mode,
                rotation_size=r,
            )
