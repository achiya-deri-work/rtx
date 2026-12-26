"""The RHT16 dW transpose is exact for both weight gradients."""

import json
from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu
from test_situ_experts import case

from rtx.autotune.situ_experts import _space, tune_situ_experts
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts

SHORT = "64x32x128"
WIDE = "64x64x256"


def test_scope():
    for scatter in (False, True):
        for capacity in (128, 1024):
            axes, seeds = _space(
                capacity,
                128,
                "hidden",
                rotation_size=16,
                square_weights=True,
                scatter_eligible=scatter,
            )
            for field in ("x_tile", "z_tile"):
                assert {SHORT, WIDE} <= set(axes[field])
                assert {SHORT, WIDE} <= {getattr(p, field) for p in seeds}
            assert any(
                p.x_tile in (SHORT, WIDE) and p.z_tile == SHORT for p in seeds[:4]
            )
            for plan in seeds:
                plan.plan(rotation_size=16, square_weights=True)
    for h in (128, 256):
        axes, _ = _space(1024, h, "hidden", rotation_size=16)
        assert all(
            SHORT not in values and WIDE not in values for values in axes.values()
        )
    for key in ("x_tile", "z_tile"):
        plan = SiTUExpertSchedule(**{key: SHORT})
        with pytest.raises(ValueError, match="64-slot"):
            plan.plan(rotation_size=16)
        with pytest.raises(ValueError, match="64-slot"):
            plan.plan(square_weights=True)


@pytest.mark.parametrize("capacity", [256, 512])
def test_first_eight_have_joint_panel(capacity):
    axes, seeds = _space(
        capacity,
        128,
        "hidden",
        rotation_size=16,
        square_weights=True,
        scatter_eligible=True,
        down_panels=(0, 384),
        packed_x_bytes=14 * 2**20,
    )
    assert any(
        p.adjoint == "paired_wide"
        and p.x_tile == WIDE
        and p.z_tile == SHORT
        and p.down_panel == 384
        and p.weights_first == (capacity < 512)
        for p in seeds[:8]
    )
    assert seeds[0].x_tile == "32x16" and seeds[0].down_panel == 0
    assert 384 in axes["down_panel"]


@gpu
@pytest.mark.parametrize(
    "c,mode,reverse,compiled",
    [(131, "wide_refine", False, False), (256, "paired_wide", True, True)],
)
def test_same_gradients(c, mode, reverse, compiled):
    args, ids, inv, dy = case(c)
    base = SiTUExpertSchedule(
        adjoint=mode,
        x_tile="32x16",
        z_tile="32x16",
        down_peaks=True,
        packed_gather=True,
        reverse_x=reverse,
    )

    def fn(x, g, w, weight, plan):
        return situ_eden_routed_experts(
            x,
            g,
            w,
            (ids, weight, inv),
            schedule=plan,
            rotation_size=16,
            square_weights=True,
            route_gradient="hidden",
        )

    if compiled:
        fn = torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
    for keep in ((0, 1, 2, 3),) if compiled else ((0, 1, 2, 3), (1, 2), (0, 3)):
        xs = [t.detach().requires_grad_(i in keep) for i, t in enumerate(args)]
        for plan in (
            base,
            replace(base, x_tile=WIDE, z_tile=SHORT),
            replace(base, x_tile=SHORT, z_tile=WIDE),
        ):
            torch.manual_seed(817)
            y = fn(*xs, plan)
            grad = torch.autograd.grad(y, [xs[i] for i in keep], dy)
            if plan is base:
                reference = (y, *grad)
                state = torch.cuda.get_rng_state()
            else:
                torch.testing.assert_close((y, *grad), reference, rtol=0, atol=0)
                assert torch.equal(state, torch.cuda.get_rng_state())


@gpu
def test_first_hit(tmp_path):
    args, ids, inv, _ = case(256)

    def tune():
        return tune_situ_experts(
            *args[:3],
            (ids, args[3], inv),
            route_gradient="hidden",
            rotation_size=16,
            square_weights=True,
            output_dir=tmp_path,
            max_trials=6,
        )

    before = torch.cuda.get_rng_state()
    result = tune()
    assert torch.equal(before, torch.cuda.get_rng_state())
    observations = [
        json.loads(line)
        for line in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    assert any(
        row["config"]["x_tile"] == SHORT and row["outcome"]["median_ms"] is not None
        for row in observations
    )
    assert any(
        row["config"]["scatter_dy"] and row["outcome"]["status"] == "ok"
        for row in observations
    )
    again = tune()
    assert again.session_id == "cache" and result.config == again.config
