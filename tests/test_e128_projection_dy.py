"""Check the QKV packer, including both dY layouts and norm gradients."""

import pytest
import torch

from benchmarks.reference_ms_eden import fp4_rne


def test_scope():
    from benchmarks import train_e128_projection_dy as t

    qkv = t.rotary.Pack
    out = t.projection.DualGradient
    with t.pair() as calls:
        assert t.rotary.Pack(True, False, heads=12).grid == (6.0, 4.0)
        assert t.projection.DualGradient(True, False).grid == (6.0, 4.0)
        with pytest.raises(AssertionError):
            t.rotary.Pack(True, False, heads=8)
        with pytest.raises(AssertionError):
            t.projection.DualGradient(True, True)
        assert calls == {"out": 1, "qkv": 1}
    assert t.rotary.Pack is qkv and t.projection.DualGradient is out


def verify_direction(x, packed, scale, partial):
    x = x.float().reshape(-1, 16)
    code = torch.stack((packed & 15, packed >> 4), -1).reshape(-1, 16).long()
    values = x.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    q = values[code % 8] * torch.where(code < 8, 1.0, -1.0)

    scale = scale.flatten().float()
    if partial:
        empty = x.abs().amax(-1) == 0
        assert empty.any()
        # On cancellation, codes alone are undefined at zero. The full
        # decoded residual must stay within one FP32 unit roundoff at 1.
        assert (q[empty] * scale[empty, None]).abs().max() <= 2.0**-24
        x, q, scale = x[~empty], q[~empty], scale[~empty]

    def score(t):
        return (x * t).sum(-1).square() / t.square().sum(-1).clamp_min(0.25)

    unit = x / x.abs().amax(-1, keepdim=True).clamp_min(1)
    choices = torch.stack([fp4_rne(unit * d) for d in (6, 4)])
    scores = score(choices)
    assert (scores[1] > scores[0]).sum() > 100
    assert (scores[0] > scores[1]).sum() > 100
    assert ((q == choices).all(-1).any(0)).all()
    torch.testing.assert_close(score(q), scores.amax(0), rtol=1e-6, atol=0)
    dot = (x * q).sum(-1)
    expected = torch.where(dot > 0, x.square().sum(-1) / dot, 0)
    torch.testing.assert_close(scale.flatten().float(), expected, rtol=0.004, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)
@pytest.mark.parametrize("tiles", [1, 2, 4])
@pytest.mark.parametrize("partial", [False, True])
def test_inverse_and_pack(tiles, partial):
    from benchmarks import train_e128_projection_dy as t

    # A quarter turn maps [a,a] to [a,-a]. For constant unit Q and K the
    # correction in RMSNorm backward is zero, and rsqrt(1+eps) rounds to one.
    gen = torch.Generator(device="cuda").manual_seed(742)
    x = torch.ones((1, 512, 2304), device="cuda", dtype=torch.bfloat16)
    w = x.new_ones(2, 64)
    c = x.new_zeros((512, 32), dtype=torch.float32)
    s = torch.ones_like(c)

    def draw(n):
        z = torch.randint(-7, 8, (512, n), device="cuda", generator=gen)
        # Peak seven in each nonzero block avoids all E2M1 midpoint ties.
        z[
            (torch.arange(512, device="cuda")[:, None] + torch.arange(n, device="cuda"))
            % 8
            == 0
        ] = 7
        z[:16] = 0
        # Zero an entire Q/K head so that even the floating-point RMSNorm
        # dot is exactly zero. In half a head, FP32 contraction can leave
        # a tiny correction from the other half (it gets its own FP4 scale).
        z[:, : 16 if partial else 32] = 0
        return z.bfloat16()

    a, b, v = draw(384), draw(384), draw(768)

    def pairs(z, sign):
        return torch.stack([z, sign * z], -1).reshape(1, 512, 12, 64)

    args = x, w, c, s, pairs(a, 1), pairs(b, 1), v.view(1, 512, 12, 64)
    dy = torch.cat([pairs(a, -1).view(512, -1), pairs(b, -1).view(512, -1), v], 1)

    def run():
        return t.rotary.transform(*args, rows=8, tiles=tiles, zero_safe=tiles > 1)

    base = run()
    with t.pair() as seen:
        qx, tx, qw, tw, peaks, part = run()
    assert seen == {"qkv": 1}
    assert torch.equal(base[-1], part)
    assert torch.equal(peaks, torch.stack([tx.amax(), tw.amax()]).float())
    if partial:
        ref, _ = t.rotary.rope.backward(*args, 8)
        torch.testing.assert_close(ref.view_as(dy), dy, rtol=0, atol=2.0**-24)
    verify_direction(dy, qx, tx, partial)
    verify_direction(dy.T, qw, tw, partial)
