"""E32 direct down dW checks against independent PyTorch calculations."""

import pytest
import torch

from benchmarks.eden_qkv_source import decode
from benchmarks.reference_ms_eden import finalize_scales, prepare_extended
from benchmarks.situ_down_save import combine, direct, weighted
from rtx._nvfp4_mlp_reference import _fp4
from rtx.experimental_situ_moe import _reduce, _scatter_dy

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def routes():
    ids = torch.stack([torch.randperm(1024, device="cuda") for _ in range(4)])
    inv = (
        ids.argsort(1) + torch.arange(4, device="cuda")[:, None] * 1024
    ).T.contiguous()
    return ids.view(32, 128), inv


@pytest.mark.parametrize("cheap", [True, False])
def test_weighted(cheap):
    torch.manual_seed(708)
    ids, inv = routes()
    slots = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn_like(ids, dtype=torch.float32)
    weight[::3] = 0
    a = torch.randn(4096, 128, 2, device="cuda", dtype=slots.dtype)
    pre = a.view(-1, 8, 16, 8, 2).transpose(1, 2).contiguous().view(-1, 256)
    q, s = weighted(pre, weight, cheap)
    gold = _reduce(slots, ids, weight, inv, True)
    for mode in (False, True):
        y, q2, s2 = combine(pre, weight, slots, ids, inv, cheap, mode)
        assert (
            torch.equal(gold, y)
            and torch.equal(q, q2)
            and torch.equal(s.view(torch.uint8), s2.view(torch.uint8))
        )
    g, u = a.float().unbind(-1)
    z = (g / 4).tanh() * g.sigmoid() * (100 * (u / 25).tanh()) * weight.reshape(-1, 1)
    t = z.view(32, 128, 128).mT.contiguous().view(-1, 16)
    actual = decode(q, s, 1 / 16).float().view_as(t)
    assert torch.all(actual[t == 0] == 0)

    def loss(scale):
        return (scale * _fp4(t / scale) - t).square().sum(-1)

    def trial(denom):
        sc = (t.abs().amax(-1, keepdim=True) * (16 / denom)).clamp(2**-6, 448).to(
            torch.float8_e4m3fn
        ).float() / 16
        return loss(sc)

    best = trial(6)
    if not cheap:
        best = torch.minimum(best, trial(4))
    # The reference uses PyTorch tanh/sigmoid and the kernel uses PTX.
    observed = (actual - t).square().sum(-1)
    assert (observed - best).abs().sum() < 0.0005 * best.sum()


def test_scattered_gradient():
    torch.manual_seed(706)
    ids, inv = routes()
    g = torch.randn(1024, 512, device="cuda")
    g[::3] = 0
    index = ids.int().flatten()
    r = torch.ones_like(index, dtype=torch.float32)
    qr, tr, g16 = _scatter_dy(g, inv, True)
    rx = torch.rand(tr.numel(), device="cuda")
    rw = torch.rand(tr.numel() * 4, device="cuda")
    qt, sr, st, fr, ft = direct(g16, index, r, tr, inv, rx, rw, 32)
    assert fr[1] == 1 / 1024 and ft[1] == 1 / 16
    for v, coins, q, s, f, scatter in [
        (g16, rx, qr, sr, fr, True),
        (g16[ids].mT.contiguous().view(-1, 128), rw, qt, st, ft, False),
    ]:
        tmp = prepare_extended(v.float())
        sc, outer = finalize_scales(
            tmp.corrected_scales, coins.view_as(tmp.corrected_scales)
        )
        ref = (tmp.values * sc.float()[..., None] * outer).reshape_as(v).bfloat16()
        if scatter:
            ref = ref[index]
        torch.testing.assert_close(decode(q, s, f[0]), ref, rtol=0.001, atol=1e-6)


def test_third_axis_candidate():
    from benchmarks.situ_down_save import third_input
    from benchmarks.situ_one_pass import pack

    torch.manual_seed(709)
    ids, inv = routes()
    x, g, w = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((1024, 512), (32, 256, 512), (32, 512, 128))
    ]
    x[::7] = 0
    x[1::8, 0] = 16
    original = pack(x, g, w, inv, 0, 0, "mixed", True)
    extra = third_input(x, g, w, inv)
    for i in (*range(10), 12, 13):
        assert torch.equal(original[i].view(torch.uint8), extra[i].view(torch.uint8))
    ref = x[ids.flatten()].float().reshape(-1, 16)

    def losses(saved):
        y = decode(saved[10], saved[11], 1 / 128).float().reshape_as(ref)
        return (y - ref).square().sum(-1)

    a, b = losses(original), losses(extra)
    assert (b <= a + 1e-6).all() and b.sum() < a.sum()
