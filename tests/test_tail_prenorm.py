"""Native pack equivalence, saved-state accounting and RMSNorm adjoint checks."""

import pytest
import torch

from benchmarks import tail_prenorm as pre
from benchmarks import tail_prenorm_dw as dw
from rtx.experimental_direct_projection import _direct_pack

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="SM12x required",
)


def test_norm_adjoint():
    torch.manual_seed(722)
    x = torch.randn(128, 512).bfloat16().requires_grad_()
    g = torch.randn(512).bfloat16().requires_grad_()
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1) + 1e-6)
    z = (xf * inv[:, None] * g.float()).bfloat16()
    dy = torch.randn_like(x)
    expected = torch.autograd.grad(z, (x, g), dy)
    actual = pre.norm_grad(dy, x, g, inv.detach())
    for a, b in zip(actual, expected, strict=True):
        assert (a.float() - b.float()).norm() < 1e-4 * b.float().norm()


@pytest.mark.parametrize("m,k", [(0, 512), (63, 1024), (128, 640)])
def test_reject(m, k):
    with pytest.raises(ValueError, match="aligned"):
        pre._buffers(torch.empty(m, k), None, None, "nv", False)


@gpu
@pytest.mark.parametrize("k", [512, 768, 1024])
@pytest.mark.parametrize("mx", [True, False])
def test_columns(k, mx):
    torch.manual_seed(719)
    m = 512
    mode = "mx" if mx else "nv"
    spec = 1 if mx else ("projection_wide", "plain", "64x128", "dw_first")
    key = pre.config(mode, spec, m, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x[:8].zero_()
    x[10:20] *= 1e-6
    x[21, 0] = 32
    g = torch.randn(k, device="cuda", dtype=torch.bfloat16)
    g[:32].zero_()
    w = torch.randn(k * 3, k, device="cuda", dtype=torch.bfloat16) * 0.02
    z, inv, q, s, qw, sw, f = pre._produce(x, g, w, mode)
    empty, r, *_ = pre._produce(x, g, w, mode, False)
    assert empty.numel() == 0 and torch.equal(inv, r)
    xt, st = dw._early(x, g, inv, mx)
    if mx:
        cfg, _ = pre.shared_schedules(1, m, k * 3, k)
        runner = pre.fp8._build_prequant_runner(
            z, w, pre.fp8._intern_prequant_config(cfg)
        )
        runner.quant_x(z, w, runner.qx, runner.qw, runner.sx, runner.sw)
        tq, ts = torch.empty_like(xt), torch.empty_like(st)
        pre.fp8.compile_mxfp8_quant(k, m, cfg.quant)(z.T.contiguous(), tq, ts)
        pairs = zip((q, s, xt, st), (runner.qx, runner.sx, tq, ts), strict=True)
    else:
        a, b, c, d, e, h, _, _, f0 = _direct_pack(z, w)
        pairs = zip((q, s, qw, sw, xt, st, f), (a, b, c, d, e, h, f0), strict=True)
    for a, b in pairs:
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    args = tuple(t.requires_grad_() for t in (x, g, w))
    dy = torch.randn(m, 3 * k, device="cuda", dtype=torch.bfloat16) * 0.01
    for path in ("baseline", "saved", "late"):
        torch.cuda.manual_seed(1813)
        if path == "baseline":
            y = pre.fused(x, g, w, spec, key)
        else:
            y = dw.project(x, g, w, spec, path == "saved")
            saved = y._base.grad_fn.saved_tensors
            assert saved[0].data_ptr() == x.data_ptr()
            assert saved[2].shape == (m,) and saved[2].dtype == torch.float32
            assert len(saved) == (6 if path == "saved" else 4)
        result = (y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state())
        if path == "baseline":
            expected = result
        else:
            for a, b in zip(result, expected, strict=True):
                assert torch.equal(a, b)
