"""Check the forward sign map, shared scale fit and fixed-dY training rule."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def reference(x, mask):
    h = torch.ones(1, 1, device=x.device)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    signs = 1 - 2 * ((mask[:, None] >> torch.arange(16, device=x.device)) & 1)
    return ((x.float().view(len(x), -1, 16) * signs) @ h / 4).view_as(x).bfloat16()


@pytest.mark.parametrize("n", [512, 1536])
def test_fused_pair(n):
    from benchmarks.direct_rotation import rotate_pair
    from benchmarks.direct_scale_probe import _pack_pair

    torch.manual_seed(630)
    for _ in range(2):
        # Dyadic inputs keep the transformed values exactly representable at the oracle's BF16 boundary.
        x, w = [
            (torch.randint(-8, 9, (rows, 512), device="cuda").bfloat16() * scale)
            for rows, scale in [(384, 0.25), (n, 1 / 256)]
        ]
        x[::17].zero_()
        mask = torch.randint(65536, (32,), dtype=torch.int32, device="cuda")
        a, b = reference(x, mask), reference(w, mask)
        torch.testing.assert_close(
            a.float() @ b.float().T, x.float() @ w.float().T, rtol=0, atol=0
        )
        want = _pack_pair(a, b, x.new_empty(0, dtype=torch.float32), True)
        got = rotate_pair(x, w, mask)
        for i, (u, v) in enumerate(zip(want, got, strict=True)):
            if i in (0, 2):
                # Matrix reduction and butterflies can assign opposite signs
                # to exact zero. All nonzero E2M1 nibbles must match exactly.
                for shift in (0, 4):
                    a, b = ((t.view(torch.uint8) >> shift) & 15 for t in (u, v))
                    assert ((a == b) | (((a | b) & 7) == 0)).all()
            else:
                assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))


@pytest.mark.parametrize("n", [512, 1536])
def test_direct_rule(n):
    from benchmarks.direct_rotation import projection
    from benchmarks.direct_scale_probe import projection as base

    torch.manual_seed(891)
    x, w = [
        (torch.randn(rows, 512, device="cuda") * scale).bfloat16().requires_grad_()
        for rows, scale in [(512, 1.0), (n, 0.02)]
    ]
    dy = torch.randn(512, n, device="cuda", dtype=x.dtype)

    def baseline(x, w, mask):
        return base(x, w, mode="base", reserve=False)

    opts = {
        "fullgraph": True,
        "dynamic": False,
        "options": {"triton.cudagraphs": False},
    }
    for a, b in [
        (baseline, projection),
        (torch.compile(baseline, **opts), torch.compile(projection, **opts)),
    ]:

        def run(fn, state, mask):
            torch.cuda.set_rng_state(state)
            y = fn(x, w, mask)
            grads = torch.autograd.grad(y, (x, w), dy)
            return y, grads, torch.cuda.get_rng_state()

        old = None
        for _ in range(2):
            mask = torch.randint(65536, (32,), dtype=torch.int32, device="cuda")
            state = torch.cuda.get_rng_state()
            y, g, r = run(a, state, mask)
            z, h, s = run(b, state, mask)
            assert torch.isfinite(z).all() and not torch.equal(y, z)
            assert old is None or not torch.equal(old, z)
            old = z
            assert torch.equal(r, s)
            torch.testing.assert_close(g, h, rtol=0, atol=0)
