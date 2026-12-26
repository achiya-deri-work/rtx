import pytest
import torch

from benchmarks import muon_activation_correction as activation
from benchmarks import muon_forward_correction as probe
from benchmarks.direct_scale_probe import projection as reference


def test_gain_and_dc():
    x = torch.tensor([[0.0] * 16, [3.0] * 16, [1.0, -1.0] * 8], dtype=torch.bfloat16)
    assert torch.equal(probe.gain(x, x * 0.5), torch.tensor([1.0, 2.0, 2.0]))
    assert torch.equal(probe.dc(x).flatten(), torch.tensor([0.0, 12.0, 0.0]))
    assert torch.equal(probe.gain(x, x * 0), torch.ones(3))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("n", [512, 1536])
def test_forward_correction(n):
    torch.manual_seed(512 + n)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, 512, device="cuda", dtype=x.dtype) * 0.02
    dy = torch.randn(256, n, device="cuda", dtype=x.dtype)
    x[0] = 0
    w[0] = 0
    x.requires_grad_()
    w.requires_grad_()
    rng = torch.cuda.get_rng_state()
    base = reference(x, w, mode="base", reserve=False)
    dx, dw = torch.autograd.grad(base, (x, w), dy)
    end = torch.cuda.get_rng_state()
    oracle = x.detach().float() @ w.detach().float().T
    err = (base.float() - oracle).norm()
    for mode in (*probe.MODES, "activation"):
        torch.cuda.set_rng_state(rng)
        impl = activation if mode == "activation" else probe
        y = impl.projection(x, w, mode)
        assert y.isfinite().all() and (y[0] == 0).all() and (y[:, 0] == 0).all()
        assert not torch.equal(y, base)
        if mode in ("weight", "activation", "both"):
            assert (y.float() - oracle).norm() < (
                0.25 if mode == "both" else 0.85
            ) * err
        a, b = torch.autograd.grad(y, (x, w), dy)
        assert torch.equal(a, dx) and torch.equal(b, dw)
        assert torch.equal(end, torch.cuda.get_rng_state())


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_compiled_gradients_keep_draws():
    # Check the same local straight-through gradient contract through Inductor.
    torch.manual_seed(902)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(1536, 512, device="cuda", dtype=x.dtype) * 0.02).requires_grad_()
    dy = torch.randn(256, 1536, device="cuda", dtype=x.dtype)

    def layer(a, b, mode):
        if mode == "base":
            return reference(a, b, mode="base", reserve=False)
        if mode == "activation":
            return activation.projection(a, b, mode)
        return probe.projection(a, b, mode)

    run = torch.compile(
        layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    start = torch.cuda.get_rng_state()
    for mode in ("base", *probe.MODES, "activation"):
        torch.cuda.set_rng_state(start)
        y = run(x, w, mode)
        grads = torch.autograd.grad(y, (x, w), dy)
        if mode == "base":
            expected = grads
            end = torch.cuda.get_rng_state()
        else:
            assert all(torch.equal(a, b) for a, b in zip(grads, expected, strict=True))
            assert torch.equal(end, torch.cuda.get_rng_state())
