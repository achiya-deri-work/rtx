"""Validate the experimental gain multiplier, softmax replay and detached STE."""

import pytest
import torch

from benchmarks.study_bidi_numerics import quantize
from rtx._mxfp8_gain import gain_attention, pack_gain


def _input(t, h, d, device="cuda"):
    return torch.randn(t, h, d, device=device, dtype=torch.bfloat16, requires_grad=True)


def test_gain_meta():
    q, k, v = (_input(91, h, 64, "meta") for h in (8, 2, 2))
    out = gain_attention(q, k, v, torch.empty(4, device="meta", dtype=torch.int32), 64)
    assert out.shape == q.shape
    assert [t.shape for t in torch.autograd.grad(out.sum(), (q, k, v))] == [q.shape, k.shape, v.shape]


gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12, reason="requires RTX SM12x"
)


def _gain(x, y):
    norm = y.square().sum(-1, True)
    return torch.where(norm > 0, (x * y).sum(-1, True) / norm, 1.0).half().float()


def _ref(q, k, v, o, dy, causal, both):
    q, k, v, o, dy = [x.detach().float().transpose(0, 1) for x in (q, k, v, o, dy)]
    mq, mk, mv, md = map(quantize, (q, k, v, dy))
    gk = _gain(k, mk)
    gq = _gain(q, mq) if both else torch.ones_like(q[..., :1])
    group = len(q) // len(k)
    repeat = lambda x: x.repeat_interleave(group, dim=0)

    def reduce(x):
        return x.unflatten(0, (-1, group)).sum(1)

    scale = q.size(-1) ** -0.5
    logits = (mq @ repeat(mk).mT) * scale * repeat(gk).mT * gq
    if causal:
        logits.masked_fill_(torch.ones_like(logits, dtype=torch.bool).triu(1), -torch.inf)
    p = logits.softmax(-1)
    exp = (logits - logits.amax(-1, True)).exp()

    def round_p(t):
        return (t * 256).to(torch.float8_e4m3fn).float() / 256

    y = (round_p(exp) @ repeat(mv)) / exp.sum(-1, True)
    dp = md @ repeat(mv).mT
    ds = quantize(p * (dp - (o * md).sum(-1, True)) * repeat(gk).mT * gq)
    return [
        x.transpose(0, 1)
        for x in (y, ds @ repeat(mk) * scale, reduce(ds.mT @ mq) * scale, reduce(round_p(p).mT @ md))
    ]


@gpu
@pytest.mark.parametrize(
    "d,h,both,causal",
    [
        (64, 8, True, False),
        (64, 8, False, False),
        (64, 2, True, True),
        (128, 8, False, True),
        (128, 2, True, False),
    ],
)
@pytest.mark.parametrize("backend", ["triton", "cute"])
def test_gain_reference(d, h, both, causal, backend):
    torch.manual_seed(197)
    lengths = [31, 0, 64, 1]
    cu = torch.tensor([0, 31, 31, 95, 96], device="cuda", dtype=torch.int32)
    q, k, v, dy = (_input(sum(lengths), heads, d) for heads in (8, h, h, 8))
    with torch.no_grad():
        k[0].zero_()
        data, codes, g = pack_gain(k, cu, 64)
        mx = data.float() * (codes.int() << 23).view(torch.float32).repeat_interleave(32, -1)
        expected = torch.cat(
            [quantize(t.transpose(0, 1)).transpose(0, 1) for t in k.split(lengths) if len(t)]
        )
        torch.testing.assert_close(mx, expected, rtol=0, atol=0)
        torch.testing.assert_close(g.float(), _gain(k.float(), mx).squeeze(-1), rtol=0.001, atol=0)
        assert (g[0] == 1).all()
    if backend == "cute":
        from rtx._mxfp8_cute import attention
        out = attention(q, k, v, cu, 64, mode=2 if both else 1, causal=causal)
    else:
        out = gain_attention(q, k, v, cu, 64, both=both, causal=causal)
    actual = [out, *torch.autograd.grad(out, (q, k, v), dy)]
    refs = [
        _ref(*row, causal, both)
        for row in zip(*(t.split(lengths) for t in (q, k, v, out, dy)), strict=True)
        if len(row[0])
    ]
    for i, x in enumerate(actual):
        expected = torch.cat([row[i] for row in refs]).bfloat16().float()
        err = (x.float() - expected).norm() / expected.norm()
        assert err < 0.003, (i, err)


@gpu
@pytest.mark.parametrize("both", [True, False])
def test_prologue_gains_and_gradients(both):
    from rtx._mxfp8_gain import prologue_gain_attention
    from rtx._qk_mxfp8_square import square_forward

    torch.manual_seed(124)
    cu = torch.tensor([0, 0, 31, 128], device="cuda", dtype=torch.int32)
    x = _input(128, 24, 64)
    q, k, v = x.chunk(3, 1)
    phase = torch.randn(128, 32, device="cuda")
    sin, cos = phase.sin(), phase.cos()
    w = (torch.rand(2, 1, 64, device="cuda") + 0.5).requires_grad_()
    lg = (torch.randn(8, 1, 1, device="cuda") * 0.15).requires_grad_()
    out = prologue_gain_attention(q, k, v, w, lg, sin, cos, 1e-5, cu, 128, both=both)
    state = out.grad_fn.saved_tensors
    for index, source in enumerate((q, k)):
        with torch.no_grad():
            a = w[index].expand(8, -1)
            b = lg.flatten() if not index else None
            data, codes, rstd = square_forward(source, a, sin, cos, 1e-5, b, cu, 128)
            assert torch.equal(data.view(torch.uint8), state[4 + 2 * index])
            assert torch.equal(codes, state[5 + 2 * index])
            if not both and index == 0:
                assert state[10] is None
                continue
            z = source.float() * rstd[..., None] * (a if index else a * lg.flatten().exp()[:, None])
            lo, hi = z.chunk(2, -1)
            c, s = cos[:, None], sin[:, None]
            orig = torch.cat((lo * c - hi * s, hi * c + lo * s), -1)
            decoded = data.float() * (codes.int() << 23).view(torch.float32).repeat_interleave(32, -1)
            torch.testing.assert_close(
                state[10 + index].float(), _gain(orig, decoded).squeeze(-1), rtol=0.001, atol=0
            )
    grads = torch.autograd.grad(out, (x, w, lg), torch.randn_like(out))
    for grad in grads:
        assert grad.isfinite().all() and grad.norm() > 0


@gpu
@pytest.mark.parametrize("fused", [False, True])
def test_compiled_gain_replay(fused):
    from rtx._mxfp8_gain import prologue_gain_attention

    torch.manual_seed(652)
    x = _input(256, 24, 64)
    phase = torch.randn(256, 32, device="cuda")
    sin, cos = phase.sin(), phase.cos()
    w = torch.ones(2, 1, 64, device="cuda", requires_grad=True)
    lg = torch.zeros(8, 1, 1, device="cuda", requires_grad=True)

    def run(x, cu):
        q, k, v = x.chunk(3, 1)
        if fused:
            return prologue_gain_attention(q, k, v, w, lg, sin, cos, 1e-5, cu, 192, both=True)
        return gain_attention(q, k, v, cu, 192, both=False)

    compiled = torch.compile(run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    for offsets in ([0, 128, 256], [0, 67, 256]):
        cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        params = (x, w, lg) if fused else (x,)
        expected = run(x, cu)
        actual = compiled(x, cu)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        dy = torch.randn_like(actual)
        for a, b in zip(
            torch.autograd.grad(actual, params, dy), torch.autograd.grad(expected, params, dy), strict=True
        ):
            assert (a - b).float().norm() < 0.002 * b.float().norm()


@gpu
def test_gain_opcheck():
    from rtx._mxfp8_gain import _backward, _forward

    q, k, v = (_input(64, 8, 64) for _ in range(3))
    cu = torch.tensor([0, 31, 64], device="cuda", dtype=torch.int32)
    y = gain_attention(q, k, v, cu, 64)
    state = tuple(t.detach() for t in y.grad_fn.saved_tensors)
    for op, args in (
        (pack_gain, (q.detach(), cu, 64)),
        (_forward, (*state[4:10], cu, 64, *state[10:], False)),
        (_backward, (torch.randn_like(y), *state, 64, False)),
    ):
        result = torch.library.opcheck(op, args)
        assert all(x == "SUCCESS" for x in result.values())
