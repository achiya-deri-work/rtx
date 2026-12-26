"""Numerical contracts for the forward-only six-scale E128 experiment."""

import pytest
import torch

from benchmarks.eden_qkv_source import decode
from benchmarks.reference_ms_eden import fp4_rne
from benchmarks.situ_h128_rotary import DirectPair
from benchmarks.situ_neighbors import OutputProjection, encode
from benchmarks.situ_rotary_panels import panels
from rtx import experimental_direct_projection as direct
from rtx.experimental_eden_projection import _pack_pair
from rtx.models.decoder import RotaryEmbedding

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def independent_error(t, outer):
    x = t.float().view(-1, 16)
    peak = x.abs().amax(-1, True)
    errors = []
    for denominator in (6, 4):
        code = (
            (peak / (denominator * outer))
            .clamp(1 / 64, 448)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .int()
        )
        for shift in (0, -1, 1):
            s = (code + shift).clamp(8, 126).byte().view(
                torch.float8_e4m3fn
            ).float() * outer
            y = fp4_rne(x * s.reciprocal()) * s
            errors.append((x - y).square().sum(-1))
    return torch.stack(errors).amin(0)


@pytest.mark.parametrize("std", [0.0, 1e-5, 1.0, 20.0])
def test_forward_grid(std):
    torch.manual_seed(127)
    x, w = [
        (torch.randn((rows, 768), device="cuda") * scale).bfloat16()
        for rows, scale in ((512, std), (768, 0.02 * std))
    ]
    x[::9] = 0
    x[1::7, 0] = 33
    x[2::7, 0] = -33
    w[::11, ::5] = -0.0
    before = torch.cuda.get_rng_state()
    old = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
    new = encode(x, w)
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert torch.equal(old[-1], new[-1])
    for i, t in enumerate((x, w)):

        def errs(pair, i=i, t=t):
            y = decode(*pair[i * 2 : i * 2 + 2], pair[-1][i])
            return (y.float() - t.float()).view(-1, 16).square().sum(-1)

        e = errs(new)
        assert torch.all(e <= errs(old) * 1.000001 + 1e-11)
        torch.testing.assert_close(
            e, independent_error(t, new[-1][i]), rtol=1e-6, atol=1e-10
        )
        if std == 1:
            # Blocks clipped even at maximum E4M3 scale cannot benefit.
            regular = t.view(-1, 16).abs().amax(1) <= 6 * 448 * new[-1][i]
            assert e.sum() < errs(old).sum()
            assert e[regular].sum() < errs(old)[regular].sum() * 0.95
        if std == 0:
            assert torch.equal(new[i * 2], old[i * 2])
            assert torch.equal(
                new[i * 2 + 1].view(torch.uint8), old[i * 2 + 1].view(torch.uint8)
            )


def test_projection_grad_and_rng():
    torch.manual_seed(713)
    x = torch.randn(
        (32768, 768), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w = (torch.randn_like(x[:768]) * 0.02).requires_grad_()
    g = torch.randn_like(x)

    def run(choice):
        torch.cuda.manual_seed(712)
        y = choice.apply(x, w, False, "k256_full_n", "plain", "64x128", "dw_first")
        return y, *torch.autograd.grad(y, (x, w), g), torch.cuda.get_rng_state()

    a, b = run(direct._Direct), run(OutputProjection)
    assert not torch.equal(a[0], b[0])
    for got, expected in zip(a[1:], b[1:], strict=True):
        assert torch.equal(got, expected)


def test_panel_packing_and_adjoint():
    torch.manual_seed(711)
    x = torch.randn(
        (32768, 768), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w = (torch.randn_like(x[:2304]) * 0.02).requires_grad_()
    norm = torch.ones((2, 64), device=x.device, dtype=x.dtype, requires_grad=True)
    c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
    grads = [torch.randn_like(x).view(-1, 512, 12, 64) for _ in range(3)]
    with torch.no_grad():
        raw, _ = panels(x, w, norm, c, s, 16384, "k256_full_n", "stream", True)
        qx, sx, qw, sw, factor = encode(x, w)
        expected = direct._gemm(qx, qw, sx, sw, factor, "k256_full_n")
        assert torch.equal(raw.flatten(0, 1), expected)

    def run(candidate):
        torch.cuda.manual_seed(714)
        plan = ((16384, "k256_full_n", candidate), "k256", "plain", "dw_first", 2)
        outputs = DirectPair.apply(x, w, norm, c, s, plan)
        dx, dw, dn = torch.autograd.grad(outputs, (x, w, norm), grads)
        return outputs, dx, dw, dn, torch.cuda.get_rng_state()

    a, b = run(False), run(True)
    # The QK adjoint depends on the new raw projection, so test it against
    # the original adjoint recomputed at the candidate output.
    assert not torch.equal(a[0][0], b[0][0])
    assert torch.equal(a[-1], b[-1])
    from benchmarks.tail_fast_rope import backward

    dy, part = backward(raw, norm.detach(), c, s, *grads, 8)
    torch.cuda.manual_seed(714)
    t = direct._Direct.apply(x, w, False, "k256_full_n", "k256", "plain", "dw_first")
    dx, dw = torch.autograd.grad(t, (x, w), dy.flatten(0, 1))
    for got, ref in zip(b[1:4], (dx, dw, part.sum(0).bfloat16()), strict=True):
        assert torch.equal(got, ref)
