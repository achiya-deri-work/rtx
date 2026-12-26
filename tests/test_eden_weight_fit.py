import pytest
import torch

from benchmarks import eden_weight_fit as wf


def test_layout_roundtrip():
    g = torch.Generator().manual_seed(74)
    q = wf.fp4_rne(torch.randn(256, 512, generator=g) * 2.8)
    s = (
        torch.randint(8, 127, (256, 32), dtype=torch.uint8, generator=g)
        .view(torch.float8_e4m3fn)
        .float()
        * wf.OUTER
    )
    data, scale = wf.encode(q, s)
    w, back = wf.unpack(data, scale)
    assert torch.equal(s, back)
    assert torch.equal(w, (q.view(256, 32, 16) * s[..., None]).flatten(1))


@pytest.mark.parametrize("reverse", [False, True])
def test_coordinate_sweep(reverse):
    g = torch.Generator().manual_seed(13)
    x = torch.randn(512, 64, generator=g)
    z = x + 0.12 * torch.randn(512, 64, generator=g)
    w = torch.randn(64, 64, generator=g) * 0.02
    s = torch.full((64, 4), 1 / 128)
    init = wf.fp4_rne(w * 128) / 128
    h, c = wf.metric_matrices(x, z, 0.03)

    def objective(q):
        return (z @ q.T - x @ w.T).square().mean(0) + 0.03 * z.square().mean() * (
            w - q
        ).square().sum(1)

    out, _ = wf.sweep(w, init.clone(), s, h, c, reverse=reverse)
    assert (objective(out) <= objective(init) + 1e-7).all()
    assert objective(out).mean() < objective(init).mean()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
def test_fitted_frozen_projection():
    from rtx._frozen_eden import _fixed_operand

    torch.manual_seed(19)
    w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    w[0].zero_()
    x = torch.randn(4096, 512, device=w.device, dtype=w.dtype)
    q, s, _ = _fixed_operand(w, True)
    a, b, f = _fixed_operand(x, False)
    z = wf.decode(a, b, f[0]).float()
    ref = x.float() @ w.float().T
    y0 = wf.unpack(q, s)[0]
    for sample in (None, x):
        data, scale = wf.fit(w, q, s, sample)
        y = wf.unpack(data, scale)[0]
        assert y[0].eq(0).all()
        if sample is None:
            assert (y - w).norm() < (y0 - w).norm()
        else:
            assert (z @ y.T - ref).norm() < (z @ y0.T - ref).norm()
