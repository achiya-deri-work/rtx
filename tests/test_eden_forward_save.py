"""Direct BF16 column packs and independent two-axis MS-EDEN oracle."""

import pytest
import torch

from benchmarks.eden_forward_save import grad, pack, project
from benchmarks.eden_qkv_source import decode
from benchmarks.reference_ms_eden import finalize_scales, prepare_extended
from rtx.experimental_eden_projection import _pack_pair

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize("m,d,n", [(128, 256, 384), (512, 512, 1536)])
def test_saved_orthogonal_axes(m, d, n):
    torch.manual_seed(718)
    sx, sw = torch.rand(2, 128, device="cuda")
    for std in [0.0, 1.0, 0.001]:
        x, w = [
            torch.empty(a * d + 1, dtype=torch.bfloat16, device="cuda")[1:]
            .view(a, d)
            .normal_(std=s)
            for a, s in [(m, std), (n, 0.02 * std)]
        ]
        x[::8, 0] = 12
        w[::4, -1] = -0.2
        result = pack(x, w, sx, sw, False, False, False)

        def ref(t, v):
            return _pack_pair(t, v, sx[:0], True)

        rows = ref(x, w)
        tx, tw = x.T.contiguous(), w.T.contiguous()
        expected = [*rows[:4], *ref(tx, tx)[:2], *ref(tw, tw)[2:4], rows[4]]
        for a, b in zip(result, expected, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        more = pack(x, w, sx, sw, False, True, False)
        for i, t in enumerate([x, w]):

            def error(p, i=i, t=t):
                return (
                    (decode(*p[i * 2 : i * 2 + 2], p[8][i]).float() - t.float())
                    .square()
                    .sum()
                )

            assert error(more) <= error(result)
        for a, b in zip(more[4:], result[4:], strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("rotate", [False, True])
def test_axis_gradients(rotate):
    torch.manual_seed(722)
    sx, sw = torch.rand(2, 128, device="cuda")
    dy = torch.randn(256, 384, device="cuda", dtype=torch.bfloat16)
    dy[::13] = 0
    for y in [dy, torch.zeros_like(dy)]:
        u = torch.rand(y.numel() // 8, device="cuda")
        result = grad(y, sx, sw, u, rotate)
        for i, (v, s, coins) in enumerate(
            zip([y, y.T], [sx, sw], u.chunk(2), strict=True)
        ):
            z = v.contiguous().float()
            if rotate:
                z = z.view(-1, 128) * torch.where(s < 0.5, -1.0, 1.0)
                for k in (1, 2, 4, 8):
                    a, b = z.reshape(-1, 2, k).unbind(1)
                    z = torch.stack([a + b, a - b], 1)
                z = z.reshape_as(v) / 4
            tmp = prepare_extended(z)
            sc, f = finalize_scales(
                tmp.corrected_scales, coins.view_as(tmp.corrected_scales)
            )
            expected = (tmp.values * sc.float()[..., None] * f).reshape_as(v).bfloat16()
            got = decode(*result[2 * i : 2 * i + 2], result[4 + i][0])
            torch.testing.assert_close(got, expected, rtol=0.001, atol=1e-6)
            assert result[4 + i][1] == (1 / 1024, 1 / 128)[i]


def test_prepared_replay_and_randomness():
    from benchmarks.compare_situ_backward import capture

    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(
            512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        w = (
            torch.randn(768, 256, device="cuda", dtype=torch.bfloat16) * 0.02
        ).requires_grad_()
        dy = torch.randn(512, 768, device="cuda", dtype=torch.bfloat16)
        f, b, y, g = capture(project, (x, w), dy)
        for seed in (512, 513):
            torch.manual_seed(seed)
            with torch.no_grad():
                x.normal_()
                w.normal_(std=0.02)
                dy.normal_()
            state = torch.cuda.get_rng_state()
            f.replay()
            b.replay()
            after = torch.cuda.get_rng_state()
            expect = [a.clone() for a in (y, *g)]
            f.replay()
            b.replay()
            assert torch.equal(y, expect[0])
            assert all(
                not torch.equal(a, t) for a, t in zip(g, expect[1:], strict=True)
            )
            torch.cuda.set_rng_state(state)
            f.replay()
            b.replay()
            assert torch.equal(after, torch.cuda.get_rng_state())
            for a, t in zip((y, *g), expect, strict=True):
                assert torch.equal(a, t)
