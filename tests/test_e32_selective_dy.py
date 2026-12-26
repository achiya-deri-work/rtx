import pytest
import torch

from benchmarks import e32_selective_dy as pack
from rtx.kernels.mxfp8_saved import launch


def test_scoped():
    previous = pack.direct._axes_impl
    with pack.specialize("qko") as counts, pytest.raises(ValueError):
        pack.direct._axes_impl(torch.empty(1, 128), None, [], seeded=True)
    assert not counts and pack.direct._axes_impl is previous
    assert pack.dual.DualGradient is pack.Standard
    for key, n in (("mx", 512), ("qko", 768), ("typo", 1536)):
        with pytest.raises(ValueError):
            pack.producer(key, n)


def tile(y, op):
    stub = torch.empty(128, dtype=torch.float32, device=y.device)
    q, t, r, s, p = pack.direct._dual_peaks_fake(y, stub, stub)
    launch(
        op, *y.shape, y, stub, stub, q, t, r, s, p.new_empty(2 * y.numel() // 4096), p
    )
    assert torch.equal(p, torch.stack((t.amax(), s.amax())).float())
    return q, t, r, s


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize("n", [512, 1536])
def test_cta_selection(n):
    gen = torch.Generator(device="cuda").manual_seed(743)
    y = torch.randn(256, n, generator=gen, device="cuda").bfloat16()
    y[:16] = 0
    y[:, ::16] = 0
    y[:, 96:112] = 0
    base = tile(y, pack.producer("nv", n))
    pair = tile(y, pack.producer("dy", n))
    three = tile(y, pack.situ_angle.Dual(True, False, grid=pack.THREE))
    for key in pack.NEW:
        ref = three if key == "qko_three" else pair
        trial = tile(y, pack.producer(key, n))
        for i, (a, b, c) in enumerate(zip(base, ref, trial, strict=True)):
            assert not torch.equal(a, b)
            active = key != ("qk" if n == 512 else "o") and key != (
                "qko_dx" if i >= 2 else "qko_dw"
            )
            expected = a.clone()
            if active:
                if n == 512:
                    expected = b
                elif i >= 2:
                    expected[:1024] = b[:1024]
                else:
                    end = 1024 * a.shape[1] // 1536
                    expected[:, :end] = b[:, :end]
            assert torch.equal(c, expected), (
                n,
                key,
                i,
                c.shape,
                (c != expected).sum().item(),
            )


def test_scale_indices():
    from benchmarks import trace_e32_selective_dy as probe

    m, k = 384, 512
    # A different marker for every scale slot. Negative two and positive one
    # distinguish the high and low nibbles of each byte.
    q = torch.full((m, k // 2), 0xC2, dtype=torch.uint8)
    scales = torch.arange(m * k // 16, dtype=torch.float32).view(m, -1)
    result = probe.decode(q, scales, 0.125)
    rows = torch.arange(m)[:, None]
    block = torch.arange(k // 16)[None, :]
    where = (
        ((rows // 128) * (k // 128) + block // 8) * 1024
        + ((block // 4) % 2) * 512
        + (rows % 32) * 16
        + (rows // 32 % 4) * 4
        + block % 4
    )
    expected = where.float() * 0.125
    assert torch.equal(result[:, ::16], expected)
    assert torch.equal(result[:, 1::16], -2 * expected)


def test_local_solve():
    from benchmarks import trace_e32_selective_dy as probe

    gen = torch.Generator().manual_seed(41)
    g = torch.randn(1536, 512, generator=gen)
    m = torch.randn(1536, 512, generator=gen)
    out = probe.solver(g, m, 0.375)
    clipped = g.bfloat16().float() * 0.375
    m.lerp_(clipped, 0.05)
    expected = clipped.lerp(m, 0.95).bfloat16().float().view(24, 64, 512)
    expected = expected / expected.norm(dim=(-1, -2), keepdim=True)
    for _ in range(5):
        gram = expected @ expected.mT
        expected = (
            3.4445 * expected + (-4.775 * gram + 2.0315 * (gram @ gram)) @ expected
        )
    torch.testing.assert_close(out, expected.reshape_as(g))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize("n", [512, 1536])
def test_product_replay(n):
    from benchmarks import trace_e32_selective_dy as probe

    gen = torch.Generator(device="cuda").manual_seed(822)

    def draw(rows, cols, scale):
        return (
            torch.randn(rows, cols, generator=gen, device="cuda") * scale
        ).bfloat16()

    dy = draw(8192, n, 0.0001)
    seed = torch.tensor([-1234, 56789], device="cuda", dtype=torch.int32)
    x, w = draw(8192, 512, 0.8), draw(n, 512, 0.02)
    role = "o" if n == 512 else "qkv"
    plan = ("unused", "plain", "64x64" if n == 512 else "64x128", "dw_first")
    ref = probe.outputs(dy, seed, x, w, "nv", plan)
    rows = probe.compare(
        dy,
        seed,
        x,
        w,
        plan,
        role,
        64,
        2,
        ref["dw"][-1],
        torch.zeros_like(w, dtype=torch.float32),
        0.5,
    )
    assert len(rows) == (6 if n == 512 else 8)
    for row in rows:
        a, b, e = row["stats"]["kernel"]
        assert a > 0 and b > 0 and e / a < 0.09
