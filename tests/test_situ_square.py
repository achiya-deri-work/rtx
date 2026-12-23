"""Validate direct NVFP4 tile reuse independently of unquantized model error."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def reference(x, outer, square):
    from rtx._nvfp4_mlp_reference import _fp4

    m, n = x.shape
    a = x.float().view(m, n // 16, 16)
    peaks = a.abs().amax(-1)
    if square:
        peaks = peaks.view(m // 16, 16, n // 16).amax(1).repeat_interleave(16, dim=0)
    scales = (peaks / (outer * 6)).clamp(2**-6, 448).to(torch.float8_e4m3fn)
    factor = scales.float().unsqueeze(-1) * outer
    return (_fp4(a * factor.reciprocal()) * factor).reshape_as(x), scales


@pytest.mark.parametrize("square", [True, False])
def test_orientations(square):
    from benchmarks.compare_nvfp4_packed_gemm import decode, row_major_scales
    from benchmarks.situ_square import dual

    torch.manual_seed(43)
    x = torch.randn(384, 768, dtype=torch.bfloat16, device="cuda")
    x[:16, :16] = 0
    x[16::32] *= 11
    x[:, 32:64] *= 0.0001
    outputs = dual(x, square)
    decoded = []
    for source, (data, scales, outer) in zip((x, x.T), outputs, strict=True):
        rows = row_major_scales(scales, *source.shape, "mma128")
        expected, s = reference(source.contiguous(), outer, square)
        assert torch.equal(s.view(torch.uint8), rows.view(torch.uint8))
        actual = decode(data, rows, outer)
        assert torch.equal(actual, expected)
        decoded.append(actual)
    assert torch.equal(decoded[0].T, decoded[1]) == square


@pytest.mark.parametrize("policy", ["independent", "W", "WX", "WXG"])
def test_direct(policy):
    from benchmarks.situ_square import Direct
    from rtx._nvfp4_mlp_reference import situ
    from rtx.experimental_ms_eden_mlp import DEFAULT
    from rtx.fp4 import _outer_tensor_scale

    torch.manual_seed(433)

    def rand(m, k, std):
        return torch.randn(m, k, device="cuda").mul_(std).bfloat16()

    x, gu, w = [
        t.requires_grad_()
        for t in (rand(256, 128, 1.0), rand(512, 128, 0.02), rand(128, 256, 0.02))
    ]
    dy = rand(256, 128, 0.01)
    y = Direct.apply(x, gu, w, policy)
    grads = torch.autograd.grad(y, (x, gu, w), dy)

    def q(t, a):
        return reference(t.contiguous(), _outer_tensor_scale(t, "power2"), a in policy)[
            0
        ]

    with torch.no_grad():
        pre = (q(x, "X") @ q(gu, "W").T).bfloat16().float()
        z, dg, du = situ(*pre.chunk(2, 1), DEFAULT)
        z = z.bfloat16()
        out = (q(z, "X") @ q(w, "W").T).bfloat16()
        dh = (q(dy, "G") @ q(w.T, "W").T).bfloat16().float()
        dp = torch.cat((dh * dg, dh * du), 1).bfloat16()
        dx = q(dp, "G") @ q(gu.T, "W").T
        dgu = q(dp.T, "G") @ q(x.T, "X").T
        dd = q(dy.T, "G") @ q(z.T, "X").T
        for a, b in zip((y, *grads), (out, dx, dgu, dd), strict=True):
            assert (a.float() - b.float()).norm() / b.float().norm() < 0.01
