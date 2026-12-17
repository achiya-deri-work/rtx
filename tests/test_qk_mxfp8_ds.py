"""Shared dS bytes and native score gradients against independent CPU rounding."""

import pytest
import torch
import triton
import triton.language as tl

from rtx.kernels.qk_mxfp8_ds import _score_gradients_mx, _square_mx, _token_mx


requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="native MX score gradients require SM120",
)


def _reference_exponent(amax):
    # frexp gives an exact mantissa comparison at the E4M3 limit (448).
    significand, exponent = torch.frexp(amax)
    return (exponent - 9 + (significand > .875)).clamp_min(-126)


def _reference_square(ds):
    m, n = ds.shape[-2:]
    tiles = ds.unflatten(-2, (m // 32, 32)).unflatten(-1, (n // 32, 32))
    amax = tiles.abs().amax(dim=(-3, -1))
    exponent = _reference_exponent(amax)
    exponent = torch.where(amax == 0, 0, exponent)
    scale = torch.exp2(exponent.float())[..., :, None, :, None]
    encoded = (tiles / scale).to(torch.float8_e4m3fn)
    decoded = (encoded.float() * scale).reshape_as(ds)
    return encoded.reshape_as(ds), (exponent + 127).to(torch.uint8), decoded


def _reference_token(values):
    tiles = values.unflatten(-2, (values.shape[-2] // 32, 32))
    scale = torch.exp2(_reference_exponent(tiles.abs().amax(-2)).float()).unsqueeze(-2)
    return ((tiles / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(values)


@triton.jit
def _score_gradient_probe(DS, Q, K, ACC, ENCODED, CODES, DQ, DK,
                          M: tl.constexpr, N: tl.constexpr, D: tl.constexpr):
    i, j, d = tl.arange(0, M), tl.arange(0, N), tl.arange(0, D)
    ij = i[:, None] * N + j[None, :]
    id = i[:, None] * D + d[None, :]
    jd = j[:, None] * D + d[None, :]
    ds = tl.load(DS + ij)
    dk = tl.load(ACC + jd)
    q, qs = _token_mx(tl.load(Q + id), M, D)
    k, ks = _token_mx(tl.load(K + jd), N, D)
    encoded, codes = _square_mx(ds, M, N)
    tl.store(ENCODED + ij, encoded)
    tl.store(CODES + tl.arange(0, M // 32)[:, None] * (N // 32) + tl.arange(0, N // 32)[None, :], codes)
    dq, dk = _score_gradients_mx(ds, q, qs, k, ks, dk, M, N)
    tl.store(DQ + id, dq)
    tl.store(DK + jd, dk)


@requires_sm120
@pytest.mark.parametrize("m,n,d", [(32, 32, 64), (32, 128, 128), (64, 64, 64)])
def test_shared_square_bytes_and_native_score_gradients(m, n, d):
    rand = torch.Generator().manual_seed(3874)
    ds = torch.randn(m, n, generator=rand) * .03125
    ds[:32, :32] = 0
    ds[0, 0] = 448
    ds[0, 1] = -1.0625  # Halfway to the next E4M3 value, rounds to even.
    if n >= 64:
        ds[0, 32] = -torch.nextafter(torch.tensor(448.), torch.tensor(float("inf")))
    if m >= 64:
        ds[32:, 32:] = 0
    q = torch.randn(m, d, generator=rand).bfloat16()
    k = torch.randn(n, d, generator=rand).bfloat16()
    q[:, ::5] *= 16
    k[:, ::3] *= .0625
    base = torch.randn(n, d, generator=rand)
    encoded = torch.empty((m, n), dtype=torch.float8_e4m3fn, device="cuda")
    codes = torch.empty((m // 32, n // 32), dtype=torch.uint8, device="cuda")
    dq, dk = (torch.empty((rows, d), dtype=torch.float32, device="cuda") for rows in (m, n))
    _score_gradient_probe[(1,)](ds.cuda(), q.cuda(), k.cuda(), base.cuda(), encoded, codes, dq, dk, m, n, d)

    expected_bytes, expected_codes, decoded = _reference_square(ds)
    torch.testing.assert_close(encoded.cpu().view(torch.uint8), expected_bytes.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(codes.cpu(), expected_codes, rtol=0, atol=0)
    for got, ref in ((dq, decoded @ _reference_token(k.float())),
                     (dk, decoded.T @ _reference_token(q.float()) + base)):
        torch.testing.assert_close(got.cpu(), ref, rtol=2.e-5, atol=2.e-7 * ref.abs().max().item())


def _reference_attention_operand(x, square):
    # The oracle uses [H,T,D] math and writes the kernel's [T,H,D] payload.
    if square:
        padded = torch.nn.functional.pad(x, (0, 0, 0, -x.size(1) % 32))
        data, codes, decoded = _reference_square(padded)
        scales = codes.repeat_interleave(32, dim=1)
    else:
        groups = x.unflatten(-1, (-1, 32))
        exponent = _reference_exponent(groups.abs().amax(-1))
        scale = torch.exp2(exponent.float())[..., None]
        codes = (exponent + 127).to(torch.uint8)
        data = (groups / scale).to(torch.float8_e4m3fn)
        decoded = (data.float() * scale).reshape(x.shape)
        data, scales = data.reshape(x.shape), codes
    return data[:, :x.size(1)].transpose(0, 1), scales[:, :x.size(1)].transpose(0, 1), decoded


@requires_sm120
@pytest.mark.parametrize("h,hk,d", [(2, 2, 128), (4, 2, 64)])
@pytest.mark.parametrize("square", [False, True])
def test_packed_mx_score_gradient_reference(h, hk, d, square):
    from rtx._qk_mxfp8_attention import _packed_backward_op

    qlens, klens = [37, 0, 1, 153], [33, 13, 39, 137]
    alpha = d ** -.5
    rand = torch.Generator().manual_seed(291)
    args, expected = [], []
    for nq, nk in zip(qlens, klens):
        q = torch.randn(h, nq, d, generator=rand)
        k = torch.randn(hk, nk, d, generator=rand)
        q[..., :32] *= 3
        k[..., -32:] *= .25
        qb, qs, q = _reference_attention_operand(q, square)
        kb, ks, k = _reference_attention_operand(k, square)
        v = torch.randn(hk, nk, d, generator=rand).bfloat16()
        do = torch.randn(h, nq, d, generator=rand).bfloat16()
        scores = (q[:, :nq] @ k[:, :nk].repeat_interleave(h // hk, 0).transpose(-2, -1)) * alpha
        visible = torch.arange(nk)[None, :] <= torch.arange(nq)[:, None] + nk - nq
        scores = scores.masked_fill(~visible, -float("inf"))
        maximum = scores.amax(-1).masked_fill(~visible.any(-1), 0.)
        weights = (scores - maximum[..., None]).exp()
        inv = weights.sum(-1).clamp_min(1.).reciprocal()
        prob = weights * inv[..., None]
        value = v.float().repeat_interleave(h // hk, 0)
        out = (prob @ value).bfloat16()
        delta = (out.float() * do.float()).sum(-1)
        ds = prob * (do.float() @ value.transpose(-2, -1) - delta[..., None])
        ds = torch.nn.functional.pad(ds, (0, -nk % 32, 0, -nq % 32))
        _, _, ds = _reference_square(ds)
        if not square:
            q = _reference_token(torch.nn.functional.pad(q, (0, 0, 0, -nq % 32)))
            k = _reference_token(torch.nn.functional.pad(k, (0, 0, 0, -nk % 32)))
        dq = (ds @ k.repeat_interleave(h // hk, 0))[:, :nq] * alpha
        dk = (ds.transpose(-2, -1) @ q)[:, :nk] * alpha
        dv = prob.bfloat16().float().transpose(-2, -1) @ do.float()
        dk, dv = (t.unflatten(0, (hk, h // hk)).sum(1) for t in (dk, dv))
        args.append((qb.view(torch.uint8), qs, kb.view(torch.uint8), ks, v.transpose(0, 1), do.transpose(0, 1),
                     out.transpose(0, 1), maximum.transpose(0, 1), inv.transpose(0, 1)))
        expected.append(tuple(t.transpose(0, 1).bfloat16() for t in (dq, dk, dv)))

    cuq, cuk = (torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
                for lengths in (qlens, klens))
    actual = _packed_backward_op(*(torch.cat(parts).contiguous().cuda() for parts in zip(*args)),
                                 cuq, cuk, max(klens), alpha, max(qlens), mx_ds=True, qk_square=square)
    for got, parts in zip(actual, zip(*expected)):
        reference = torch.cat(parts).float()
        errors = got.cpu().float() - reference
        assert errors.norm() <= .0025 * reference.norm() + 1.e-6
        assert errors.abs().max() <= .012 * reference.abs().max() + 5.e-6
