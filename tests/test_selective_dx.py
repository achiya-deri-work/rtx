import pytest
import torch

from benchmarks import selective_dx as dx


def test_scoped():
    initial = dx.direct._axes_impl
    for width, n in [(64, 192), (512, 1024), (0, 0), (1024, 1536)]:
        with pytest.raises(ValueError):
            dx.producer(width, n)
    with dx.specialize(512) as seen:
        for n, seeded in [(512, False), (2048, True)]:
            with pytest.raises(ValueError):
                dx.direct._axes_impl(torch.empty(1, n), None, [], seeded=seeded)
    assert (
        dx.direct._axes_impl is initial
        and dx.dual.DualGradient is dx.Native
        and not seen
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize("width", [512, 1024])
@pytest.mark.parametrize("qkv", [True, False])
def test_bytes(width, qkv):
    from rtx.kernels.mxfp8_saved import launch

    gen = torch.Generator(device="cuda").manual_seed(748)
    n = 3 * width if qkv else width
    m = 384

    def draw(rows, cols):
        return torch.randn(rows, cols, device="cuda", generator=gen).bfloat16()

    y = draw(m, n)
    y[:32] = 0
    y[:, ::16] = 0
    y[:, 64:80] = 0
    stub = y.new_empty(128, dtype=torch.float32)

    def tile(op):
        q, t, r, s, p = dx.direct._dual_peaks_fake(y, stub, stub)
        launch(op, m, n, y, stub, stub, q, t, r, s, p.new_empty(2 * m * n // 4096), p)
        assert torch.equal(p, torch.stack([t.amax(), s.amax()]).float())
        return q, t, r, s

    nv = tile(dx.Native(True, False))
    dy = tile(dx.situ_angle.Dual(True, False, grid=dx.PAIR))
    test = tile(dx.producer(width, n))
    for i, (base, all_pair, got) in enumerate(zip(nv, dy, test, strict=True)):
        assert not torch.equal(base, all_pair)
        expected = base.clone()
        if i < 2:
            last = 2 * base.size(1) // 3 if qkv else base.size(1)
            expected[:, :last] = all_pair[:, :last]
        assert torch.equal(expected, got)
    seed = torch.tensor([42, -635], device="cuda", dtype=torch.int32)
    for sources in ([], [draw(m, width), draw(n, width)]):

        def run(sources=sources):
            return dx.direct._axes_impl(y, seed, sources, seeded=True)

        base = run()
        with dx.specialize(width) as seen:
            actual = run()
        assert seen == {"qkv" if qkv else "o": 1, "fresh" if sources else "prepared": 1}
        assert not torch.equal(actual[0], base[0])
        if qkv:
            assert torch.equal(actual[0][:, width:], base[0][:, width:])
        for j in (2, 3, 5, *range(6, len(base))):
            assert torch.equal(actual[j].view(torch.uint8), base[j].view(torch.uint8))
