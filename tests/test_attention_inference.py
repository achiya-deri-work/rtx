"""Forward-only RTX MXFP8 attention with ordinary BF16 inputs."""

import math

import pytest
import torch
import torch.nn.functional as F

from rtx import flash_attention


def mx(q, k, v, **kwargs):
    return flash_attention(q, k, v, inference_precision="mxfp8", **kwargs)


def test_policy():
    q = torch.empty((1, 33, 2, 64), device="meta", dtype=torch.bfloat16)
    assert mx(q, q, q).shape == q.shape
    with pytest.raises(ValueError, match="inference_precision"):
        flash_attention(q, q, q, inference_precision="bad")
    with pytest.raises(ValueError, match="sinks"):
        mx(q, q, q, sink_logit=0.)
    with pytest.raises(RuntimeError, match="forward-only"):
        mx(q.requires_grad_(), q, q)


gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                         reason="SM120 required")


def reference(q, k, v, causal, scale):
    if not k.size(0):
        return torch.zeros_like(q, dtype=torch.float32)
    ratio = q.size(1) // k.size(1)
    q = q.float().transpose(0, 1)
    k, v = (t.float().transpose(0, 1).repeat_interleave(ratio, dim=0) for t in (k, v))
    score = (q @ k.transpose(-2, -1)) * scale
    if causal:
        n, m = score.shape[-2:]
        mask = torch.ones_like(score, dtype=torch.bool).tril(m - n)
        score = score.masked_fill(~mask, -torch.inf)
    return (torch.nan_to_num(score.softmax(-1)) @ v).transpose(0, 1)


def check(output, ref):
    assert torch.isfinite(output).all()
    assert output.dtype == torch.bfloat16 and output.is_contiguous()
    assert (output.float() - ref).norm() <= .10 * ref.norm() + 1.e-6
    if (ref == 0).all(-1).any():
        assert not output[(ref == 0).all(-1)].count_nonzero()


@gpu
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("n,m,h,g", [(1, 1, 2, 2), (1, 65, 32, 4), (131, 67, 8, 2),
                                      (63, 97, 6, 6), (257, 257, 8, 8), (1025, 1025, 4, 4)])
def test_dense(d, causal, n, m, h, g):
    torch.manual_seed(551)
    q, k, v = [torch.randn(2, heads, length, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for length, heads in ((n, h), (m, g), (m, g))]
    result = mx(q, k, v, causal=causal)
    for i in range(2):
        check(result[i], reference(q[i], k[i], v[i], causal, 1/math.sqrt(d)))


@gpu
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
def test_ragged(d, causal):
    torch.manual_seed(11)
    qq, kk = [0, 33, 33, 98, 101], [0, 0, 11, 74, 120]
    cuq, cuk = (torch.tensor(ids, device="cuda", dtype=torch.int32) for ids in (qq, kk))
    q, k, v = [torch.randn(n, h, d * 2, device="cuda", dtype=torch.bfloat16)[..., ::2]
               for n, h in ((qq[-1], 8), (kk[-1], 2), (kk[-1], 2))]
    def call(q, k, v):
        return mx(q, k, v, causal=causal, cu_seqlens_q=cuq, cu_seqlens_k=cuk,
                  max_seqlen_q=65, max_seqlen_k=63, scale=-.081)
    out = call(q, k, v)
    for i in range(4):
        a, b = slice(*qq[i:i + 2]), slice(*kk[i:i + 2])
        check(out[a], reference(q[a], k[b], v[b], causal, -.081))
    v[74:] = 500
    k[74:] = -500
    torch.testing.assert_close(out[:98], call(q, k, v)[:98], atol=0, rtol=0)


@gpu
@pytest.mark.parametrize("causal", [False, True])
def test_cute_cross_attention_and_empty_rows(causal):
    from rtx._attention_inference import _launch_cute, _launch_triton

    torch.manual_seed(51)
    # Distinct offsets and deliberately unaligned rows. The first example
    # has no keys and the second has an entirely masked causal prefix.
    cuq, cuk = (torch.tensor(row, device="cuda", dtype=torch.int32)
                for row in ([0, 1, 102, 132], [0, 0, 65, 211]))
    q, k, v = [torch.randn(n, h, 129, device="cuda", dtype=torch.bfloat16)[..., 1:]
               for n, h in ((132, 4), (211, 2), (211, 2))]
    args = (q, k, v, cuq, cuk, 101, 146, causal, .071)
    lse = torch.empty((4, 132), dtype=torch.float32, device="cuda")
    reference_lse = torch.empty_like(lse)
    ref = _launch_triton(*args, lse=reference_lse)
    out = _launch_cute(*args, lse=lse)
    torch.testing.assert_close(lse, reference_lse, atol=2e-5, rtol=1e-5)
    assert torch.isneginf(lse[:, :37 if causal else 1]).all()
    assert not out[:37 if causal else 1].count_nonzero()
    assert (out.float() - ref.float()).norm() < .005 * ref.float().norm()


@gpu
def test_dispatch():
    from rtx._attention_inference import forward

    q, k, v = torch.randn(3, 2, 128, 6, 64, device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(forward, (q, k, v, None, None, 128, 128, False, .125))
    compiled = torch.compile(mx, fullgraph=True, dynamic=True)
    for length in [128, 93]:
        args = [x[:, :length] for x in (q, k, v)]
        torch.testing.assert_close(compiled(*args), mx(*args), atol=0, rtol=0)
    assert not mx(q, k[:, :0], v[:, :0]).count_nonzero()
    assert mx(q[:, :0], k, v).shape == q[:, :0].shape


def _quantize_f32(x, axes):
    # Independent numerical oracle. E8M0 scales are powers of two, chosen
    # by the smallest power that puts the entire block within E4M3 ±448.
    limit = x.abs().amax(axes, keepdim=True) / 448.
    factor = torch.exp2(limit.clamp_min(2. ** -126).log2().ceil())
    return (x / factor).to(torch.float8_e4m3fn).float() * factor


@gpu
@pytest.mark.parametrize("d", [64, 128])
def test_single_tile_arithmetic(d):
    torch.manual_seed(351)
    q, k, v = torch.randn(3, 1, 64, 4, d, device="cuda", dtype=torch.bfloat16)
    actual = mx(q, k, v)
    a, b, c = [x[0].float().transpose(0, 1) for x in (q, k, v)]
    a, b = [_quantize_f32(x.unflatten(-1, (-1, 32)), (-1,)).flatten(-2) for x in (a, b)]
    c = _quantize_f32(c.reshape(4, 2, 32, d // 32, 32), (2, 4)).reshape_as(c)
    # Avoid using the implementation's quantizers or scaled-dot operator.
    score = (a @ b.transpose(-2, -1)) / math.sqrt(d)
    p = torch.exp(score - score.amax(-1, keepdim=True))
    rounded = (p * 256).to(torch.float8_e4m3fn).float() / 256
    expected = ((rounded @ c) / p.sum(-1, keepdim=True)).transpose(0, 1)
    assert (actual[0].float() - expected).norm() < .004 * expected.norm()


@gpu
def test_changed_offsets_fullgraph():
    torch.manual_seed(123)
    q, k, v = torch.randn(3, 160, 8, 64, device="cuda", dtype=torch.bfloat16)
    def call(q, k, v, cu):
        return mx(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                  max_seqlen_q=128, max_seqlen_k=128, causal=True)
    compiled = torch.compile(call, fullgraph=True)
    for cuts in ([0, 40, 160], [0, 128, 160]):
        cu = torch.tensor(cuts, device="cuda", dtype=torch.int32)
        got = compiled(q, k, v, cu)
        torch.testing.assert_close(got, call(q, k, v, cu), atol=0, rtol=0)
        for start, end in zip(cuts, cuts[1:]):
            check(got[start:end], reference(q[start:end], k[start:end], v[start:end], True, .125))
