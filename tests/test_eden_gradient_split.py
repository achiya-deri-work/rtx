"""Ensure the SiTU diagnostic changes only the requested local VJPs."""

import pytest
import torch
from torch.nn.functional import linear

from benchmarks.eden_gradient_split import reference_situ, split_vjp


def _evaluate(fn, args, dy):
    y = fn(*args)
    return y.detach(), *torch.autograd.grad(y, args, dy)


def _check(native, reference, args, dy, *, compiled=False):
    def run(fn):
        if compiled:
            fn = torch.compile(fn, fullgraph=True, dynamic=False)
        torch.manual_seed(711)
        values = _evaluate(fn, args, dy)
        return values, torch.cuda.get_rng_state() if dy.is_cuda else None

    nv, rng = run(native)
    bf, _ = run(reference)
    for a, b in zip(nv, bf, strict=True):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert not torch.equal(a, b)

    def evaluate(x, w):
        return run(lambda *a: split_vjp(native, reference, a, x, w))

    for x, w in ((True, False), (False, True), (True, True)):
        got, state = evaluate(x, w)
        if rng is not None and not compiled:
            assert torch.equal(rng, state)
        expected = (nv[0], bf[1] if x else nv[1], *(bf[2:] if w else nv[2:]))
        for a, b in zip(got, expected, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_split_toy():
    def native(x, w, b):
        return linear(x.sin(), w.cos(), 2 * b)

    args = tuple(torch.randn(s, requires_grad=True) for s in ((7, 5), (3, 5), (3,)))
    _check(native, linear, args, torch.randn(7, 3))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)
@pytest.mark.parametrize("kind", ["attention", "mlp"])
@pytest.mark.parametrize("compiled", [False, True])
def test_split_sm120(kind, compiled):
    from benchmarks.train_eden_projection import StackSiTU
    from rtx.experimental_eden_projection import eden_projection
    from rtx.experimental_situ_eden import situ_eden

    torch.manual_seed(19)
    m, d, h = 1024, 768, 1280

    def data(rows, cols, scale=1):
        x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
        return (x * scale).requires_grad_()

    x = data(m, d)
    if kind == "attention":

        def projection(a, w):
            return eden_projection(a, w, packing="fixed", joint_dy=True, k128=True)

        _check(
            projection,
            linear,
            (x, data(3 * d, d, 0.02)),
            data(m, 3 * d).detach(),
            compiled=compiled,
        )
    else:
        schedule = StackSiTU(torch.nn.Identity(), "fixed").schedule

        def mlp(a, w, down):
            return situ_eden(a, w, down, schedule=schedule, rotation_size=16)

        _check(
            mlp,
            reference_situ,
            (x, data(2 * h, d, 0.02), data(d, h, 0.02)),
            data(m, d).detach(),
            compiled=compiled,
        )


def test_effects_and_initial_forward_guard():
    from benchmarks.report_eden_gradient_split import check_pairing, contrasts

    effects = contrasts({"fixed": 1.0, "dx": 0.9, "dw": 1.05, "both": 0.8, "mx": 0.75})
    assert effects["dx_mean_effect"] == pytest.approx(-0.175)
    assert effects["dw_mean_effect"] == pytest.approx(-0.025)
    assert effects["interaction"] == pytest.approx(-0.15)
    assert effects["remaining_vs_mx"] == pytest.approx(0.05)
    records = [
        {
            "seed": 711,
            "projections": "fixed",
            "split_source": "test",
            "recipe_id": "test",
            "optim_recipe": {},
            "model_spec": {},
            "init_hash": "test",
            "records": [{"common": 2, "native": i}],
        }
        for i in (1, 2)
    ]
    with pytest.raises(ValueError, match="forward"):
        check_pairing(records)
