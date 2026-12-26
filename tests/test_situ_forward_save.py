"""Check H128 direct BF16 dW columns and the changed gate/up gradient in isolation."""

import pytest
import torch

from benchmarks.compare_situ_forward_save import plans
from benchmarks.compare_situ_mx import inputs, oracle
from benchmarks.compare_situ_step import dynamic
from benchmarks.eden_qkv_source import decode
from benchmarks.reference_ms_eden import fp4_rne
from benchmarks.situ_forward_save import columns, study

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def reference(t, fx, cheap):
    a = t.reshape(-1, 16)
    peak = a.abs().amax(-1, keepdim=True)

    def fit(grid):
        scale = (peak / (grid * fx)).clamp(2**-6, 448).to(
            torch.float8_e4m3fn
        ).float() * fx
        z = fp4_rne(a * scale.reciprocal()) * scale
        return z, (z - a).square().sum(-1, keepdim=True)

    z, err = fit(6)
    if not cheap:
        other, err2 = fit(4)
        z = torch.where(err2 < err, other, z)
    return z.reshape_as(t)


@pytest.mark.parametrize("cheap", [False, True])
def test_transpose(cheap):
    torch.manual_seed(714)
    e, c, d, n = 4, 256, 512, 512
    x = (
        torch.empty(n * d + 1, device="cuda", dtype=torch.bfloat16)[1:]
        .view(n, d)
        .normal_()
    )
    x[:, :16] = 0
    x[::3, -1] = 32
    eq = 2.0 ** torch.randint(-1, 2, (n,), device="cuda")
    fx = torch.tensor([2**-8], device="cuda")
    for _ in range(2):
        ids = torch.randperm(e * c, device="cuda").reshape(e, c) % n
        raw = (x.float() / eq[:, None])[ids]
        expected = reference(raw.transpose(1, 2).reshape(e * d, c), fx, cheap)
        q, s, xq, xs, r, index = columns(x, ids, eq, fx, True, cheap)
        assert torch.equal(decode(q, s, fx), expected)
        assert torch.equal(decode(xq, xs, fx), reference(raw.reshape(-1, d), fx, False))
        assert torch.equal(index, ids.flatten().int())
        assert torch.equal(r, eq[index])
        for a, b in zip((q, s), columns(x, ids, eq, fx, False, cheap), strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("cheap", [False, True])
def test_changed_gradient(cheap):
    cfg = plans(0)[1]
    args, ids, inv, dy = inputs((4, 256, 2, 512, 128))
    x, g, w, v = args
    route = ids, v, inv
    ref = oracle(args, ids, inv, dy)
    for seed in (714, 715):
        previous = None
        for mode in ("nv", "late", "joined", "mixed", "both"):
            torch.manual_seed(seed)
            y = (
                dynamic("nv", cfg, x, g, w, route)
                if mode == "nv"
                else study(x, g, w, route, cfg, mode, cheap)
            )
            values = (y, *torch.autograd.grad(y, args, dy))
            if mode == "nv":
                control = values
                state = torch.cuda.get_rng_state()
                continue
            assert torch.equal(state, torch.cuda.get_rng_state())
            for j in (0, 1, 3, 4):
                assert torch.equal(values[j], control[j])
            if previous is not None:
                assert torch.equal(values[2], previous)
            previous = values[2]
            assert (previous.float() - ref[2]).norm() < 0.4 * ref[2].norm()

    with pytest.raises(ValueError, match="Full balanced"):
        study(
            x,
            g,
            w,
            (ids[:, :-1].contiguous(), v[:, :-1].contiguous(), inv),
            cfg,
            "joined",
            cheap,
        )


@pytest.mark.parametrize("mode,first", [("clip", 6.0), ("shift", 4.25)])
def test_square_weight_candidates(mode, first):
    from benchmarks.situ_weight_grids import use_grid
    from rtx.experimental_situ_moe import _square_weights

    torch.manual_seed(715)
    x = torch.randn(512, 128, device="cuda", dtype=torch.bfloat16)
    x[0:16, 16:32] = 0
    f = torch.tensor([2**-8], device="cuda")
    tiles = x.float().view(-1, 16, 8, 16).transpose(1, 2).flatten(2)
    peak = tiles.abs().amax(-1, keepdim=True)

    def fit(grid):
        scale = (peak / (grid * f)).clamp(2**-6, 448).to(
            torch.float8_e4m3fn
        ).float() * f
        z = fp4_rne(tiles * scale.reciprocal()) * scale
        return z, (z - tiles).square().sum(-1, keepdim=True)

    a, la = fit(first)
    b, lb = fit(6.75)
    ref = torch.where(lb < la, b, a).view(-1, 8, 16, 16).transpose(1, 2).reshape_as(x)
    with use_grid(mode):
        q, s, qt, st = _square_weights(x, f, 2, False, True, 0)
    assert torch.equal(decode(q, s, f), ref)
    assert torch.equal(
        decode(qt, st, f), ref.view(2, 256, 128).transpose(1, 2).reshape(-1, 256)
    )
