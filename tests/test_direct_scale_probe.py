"""Numerical tests for the isolated D512 projection factorial."""

import pytest
import torch

from benchmarks.direct_scale_probe import _nearest, _refit
from benchmarks.eden_qkv_source import decode
from benchmarks.reference_ms_eden import prepare_extended
from rtx.experimental_eden_projection import _pack_pair

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize("std", [1.0, 0.000001, 0.0])
def test_refit_nearest(std):
    torch.manual_seed(716)
    x, w, y = [
        torch.randn(*s, device="cuda").mul_(a).bfloat16()
        for s, a in [
            ((512, 512), std),
            ((1536, 512), std * 0.02),
            ((512, 1536), std * 0.001),
        ]
    ]
    x[::4] = 0
    if std:
        x[1::7, 0] = 30
    u = torch.rand(128, device=x.device)
    base = _pack_pair(x, w, u[:0], True)
    fit = _refit(x, w)
    near = _nearest(y, u, [x, w])
    for i, t in enumerate((x, w)):
        assert torch.equal(base[2 * i], fit[2 * i])
        assert torch.equal(base[-1], fit[-1])

        def err(pack, t=t, i=i):
            return (
                (decode(*pack[2 * i : 2 * i + 2], pack[-1][i]).float() - t.float())
                .reshape(-1, 16)
                .square()
                .sum(1)
            )

        assert (err(fit) <= err(base) + 1e-8).all()
    for i, v in enumerate((y, y.T)):
        tmp = prepare_extended(v.contiguous().float())
        z = tmp.corrected_scales.float()
        outer = torch.where(z.amax() > 0, z.amax() * (1.0 / 448.0), 1.0)
        torch.testing.assert_close(near[4 + i][0], outer, atol=0, rtol=1e-6)
        sc = (z / outer).clamp_max(448.0).to(torch.float8_e4m3fn)
        expected = (tmp.values * sc.float()[..., None] * outer).reshape_as(v).bfloat16()
        got = decode(*near[2 * i : 2 * i + 2], near[4 + i][0])
        torch.testing.assert_close(got, expected, rtol=0.001, atol=1e-9)
