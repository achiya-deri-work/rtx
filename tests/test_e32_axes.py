"""Exercise actual projection packing on gradients with both signs of zero."""

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("qk", [False, True])
def test_axes_guard(qk):
    from benchmarks.e32_axes import GuardedInput, schedule
    from rtx._eden_dx_fit import _axes
    from rtx.kernels import eden_dx_fit

    m, d = 256, 512
    n = d * 3 if qk else d
    seeds = torch.tensor([1234, 77], dtype=torch.int64, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(741)

    def values(rows, cols):
        return torch.randn(
            rows, cols, dtype=torch.bfloat16, device="cuda", generator=gen
        )

    x, w = values(m, d), values(n, d)
    other = eden_dx_fit.InputGradient
    for exp in (-65, -12, 0, 30):
        y = values(m, n).mul_(2.0**exp)
        y[::7] = 0.0
        y[:, ::11] = -0.0
        y[1, :16] = 0.0
        y[1, 0] = 2.0**exp
        for sources in ([], [x, w]):
            ref = _axes(y, seeds, sources, qk, 1)
            with schedule("zero"):
                assert eden_dx_fit.InputGradient is GuardedInput
                actual = _axes(y, seeds, sources, qk, 1)
            assert eden_dx_fit.InputGradient is other
            for i, (a, b) in enumerate(zip(actual, ref, strict=True)):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (i, exp)


def test_axis_report():
    from pathlib import Path

    from benchmarks.report_e32_axes import screen, training

    folder = Path("docs/nvfp4_goal/masked_e32/stack/axes")
    kernels = list(screen(folder))
    assert len(kernels) == 80
    updates = list(training(folder))
    assert len(updates) == 10
    for row in updates:
        if row["arm"] == "mx_side_v4_count":
            assert row["vs_mx"] == 1
        if row["arm"] == "nv_side_v4_count":
            assert row["vs_nv"] == 1
