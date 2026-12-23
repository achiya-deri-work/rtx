"""Dense SiTU numerical integration for the explicit NVFP4 backward."""

import pytest
import torch

from rtx.experimental_ms_eden_mlp import DEFAULT, forward_config, ms_eden_mlp

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="SM12x required",
)


def test_meta_contract():
    def bf(*size):
        return torch.empty(size, device="meta", dtype=torch.bfloat16)

    assert ms_eden_mlp(bf(2, 64, 128), bf(512, 128), bf(384, 256)).shape == (2, 64, 384)
    with pytest.raises(ValueError, match="divisible"):
        ms_eden_mlp(bf(127, 128), bf(512, 128), bf(128, 256))
    config = forward_config(2560, four_over_six=True)
    assert config.rejection(8192, 1024, 2560, 1024) is None
    assert (
        config.gate_up.quant.block_scale_selection
        == config.down.quant.block_scale_selection
        == "four_over_six"
    )


@gpu
@pytest.mark.parametrize(
    "mask",
    [
        (True, True, True),
        (False, False, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_matches_component_oracle(mask):
    from rtx._nvfp4_mlp_reference import quant4, situ
    from rtx.experimental_ms_eden import _random_gradient
    from rtx.fp4_mlp import nvfp4_mlp

    torch.manual_seed(505)

    def rand(*shape):
        return (torch.randn(*shape, device="cuda") * 0.1).bfloat16()

    x, gu, w = rand(2, 64, 128), rand(512, 128), rand(128, 256)
    dy = rand(2, 64, 128)
    args = (x, gu, w)
    for t, b in zip(args, mask, strict=True):
        t.requires_grad_(b)
    y = ms_eden_mlp(*args)
    assert torch.equal(y, nvfp4_mlp(*args, config=DEFAULT))
    state = torch.cuda.get_rng_state()
    y.backward(dy)
    torch.cuda.set_rng_state(state)
    with torch.no_grad():
        x2, dy2 = x.flatten(0, 1), dy.flatten(0, 1)
        c = DEFAULT.gate_up
        proj = (
            quant4(x2, c, c.x_scale_region_rows)
            @ quant4(gu, c, c.weight_scale_region_rows).T
        )
        prod, dg, du = situ(*proj.chunk(2, -1), DEFAULT)
        if mask[0] or mask[1]:
            dh = _random_gradient(dy2, w, "dx", "{}").float()
            dp = torch.cat((dh * dg, dh * du), 1).bfloat16()
        dd = _random_gradient(dy2, prod.bfloat16(), "dw", "{}") if mask[2] else None
        dx = _random_gradient(dp, gu, "dx", "{}").view_as(x) if mask[0] else None
        dgu = _random_gradient(dp, x2, "dw", "{}") if mask[1] else None
        for t, r in zip(args, (dx, dgu, dd), strict=True):
            if r is None:
                assert t.grad is None
            else:
                assert torch.isfinite(t.grad).all()
                assert (t.grad.float() - r.float()).norm() / r.float().norm() < 0.025


@gpu
def test_graph_two_outstanding_and_rng():
    from rtx.fp4_mlp import nvfp4_mlp

    fn = torch.compile(ms_eden_mlp, fullgraph=True, dynamic=False)
    torch.manual_seed(412)

    def rand(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    args = [(rand(128, 128), rand(256, 128), rand(256, 128)) for _ in range(2)]
    ys = [fn(*a) for a in args]
    for a, y in reversed(list(zip(args, ys, strict=True))):
        assert torch.equal(y, nvfp4_mlp(*a, config=DEFAULT))
        dy = torch.randn_like(y)
        grads = torch.autograd.grad(y, a, dy)
        assert all(g.dtype == torch.bfloat16 and g.isfinite().all() for g in grads)
    repeated = torch.autograd.grad(fn(*a), a, dy)
    assert not torch.equal(grads[0], repeated[0])
