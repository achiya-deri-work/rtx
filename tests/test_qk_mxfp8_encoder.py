"""Bidi MHA64 encoder mask, derivatives, packed tails and compiler checks."""
from itertools import accumulate

import pytest
import torch

import rtx
from rtx._qk_mxfp8_projected import projected_attention
from rtx._qk_mxfp8_square import square_prologue
from rtx.autotune.mxfp8_attention import _candidates

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                          reason="requires Blackwell RTX")


def test_schedule_contract():
    args = ((512,) * 16, 8, 8, 64, 4)
    assert _candidates(*args, causal=False) == (7, 6, 1)
    assert 7 not in _candidates(*args)
    with pytest.raises(ValueError, match="bidirectional"):
        _candidates(*args, causal=False, compact=True)
    with pytest.raises(ValueError, match="causal=False"):
        projected_attention(*([None] * 8), schedule=7)


def _step(layer, args, cu, bound, schedule):
    q, k, v, w, sin, cos = args
    qm, km = square_prologue(layer, q, k, sin, cos, cu, bound, schedule=schedule)
    return projected_attention(qm, km, v, w, cu, cu, bound, bound, mx_pv=True, mx_dv=True,
                               mx_ds=True, qk_square=True, fused_delta=True, correction="decoded",
                               schedule=schedule, causal=False)


def _inputs(lengths):
    torch.manual_seed(839)
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    layer = rtx.RMSNormRoPEScale(8, 64, initial_scale=1., device="cuda", output_format="mxfp8")
    q, k, v = [torch.randn((sum(lengths), 8, 64), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    w = torch.eye(512, device="cuda", dtype=q.dtype)
    a = torch.randn(len(q), 32, device="cuda")
    return layer, (q, k, v, w, a.sin(), a.cos()), cu


@cuda
def test_exact_pulse():
    layer, args, cu = _inputs((513, 512) * 8)
    q, k, v, w = args[:4]
    q.zero_()
    k.zero_()
    v.zero_()
    v[1024] = 1
    for t in args[:4]:
        t.requires_grad_()
    y = _step(layer, args, cu, 513, 7)
    dy = torch.zeros_like(y)
    dy[513] = 1
    grads = torch.autograd.grad(y, (*args[:4], *layer.parameters()), dy)
    expected = torch.zeros_like(y)
    expected[513:1025] = 1 / 512
    refs = (expected, None, None, expected.view_as(v), torch.full_like(w, 1 / 512), None, None)
    for x, ref in zip((y, *grads), refs, strict=True):
        torch.testing.assert_close(x, torch.zeros_like(x) if ref is None else ref, atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("compiled,learn_rope", [(False, False), (False, True), (True, False)])
def test_encoder_gradients(compiled, learn_rope):
    lengths = (0, 1, 31, 32, 33, 63, 64, 127) + (256,) * 8
    layer, args, cu = _inputs(lengths)
    with torch.no_grad():
        layer.rmsnorm_weight.uniform_(.75, 1.25)
        layer.scales.uniform_(-.25, .25)
    tensors = (*args[:6 if learn_rope else 4], *layer.parameters())
    for t in tensors:
        t.requires_grad_()
    dy = torch.randn_like(args[0].flatten(1))

    def run(step, schedule):
        y = step(layer, args, cu, 256, schedule)
        return (y.detach(), *torch.autograd.grad(y, tensors, dy))

    step = torch.compile(_step, fullgraph=True) if compiled else _step
    for _ in range(2):
        reference = run(_step, 6)
        actual = run(step, 7)
        for value, ref in zip(actual, reference, strict=True):
            assert torch.isfinite(value).all()
            err = (value.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
            assert err < .001, err.item()
        with torch.no_grad():
            args[0].normal_()
            dy.normal_()


@cuda
def test_paired_backward_contract():
    from rtx._qk_mxfp8_encoder import _pair_backward
    from rtx._qk_mxfp8_square import square_forward

    layer, args, cu = _inputs((33, 64))
    q, k, _, _, sin, cos = args
    w, gain = (p.detach() for p in layer.parameters())
    a = square_forward(q, w[0].expand(8, 64), sin, cos, layer.eps, gain.flatten(), cu, 64)
    b = square_forward(k, w[1].expand(8, 64), sin, cos, layer.eps, None, cu, 64)
    torch.library.opcheck(_pair_backward, (q.float(), k, w, gain, sin, cos,
                                           a[0].view(torch.uint8), *a[1:], b[0].view(torch.uint8), *b[1:]))


def test_tuning_cache_distinguishes_masks(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from rtx.autotune.mxfp8_attention import tune
    from rtx.autotune.winners import DeviceFingerprint

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(DeviceFingerprint, "current", lambda device: SimpleNamespace(identifier="test"))
    seen = []

    def trial(i):
        seen.append(i)
        return {"paired_speedup": 1.05, "block_speedups": [1.05] * 4}

    args = dict(lengths=(1024,) * 16, heads=8, kv_heads=8, width=64,
                recipe="mx_square_decoded", evaluate=trial, root=tmp_path, budget=2)
    assert tune(**args, causal=False)[0] == 7
    assert tune(**args, causal=True)[0] == 8
    assert tune(**args, causal=False) == (7, {})
    assert seen == [7, 8]


@cuda
def test_encoder_fp32_reference():
    """Check random gradients against ordinary attention independent of RTX tiling."""
    lengths = (129, 256) * 8
    layer, args, cu = _inputs(lengths)
    q, k, v, w, sin, cos = args
    tensors = (*args[:4], *layer.parameters())
    for t in tensors:
        t.requires_grad_()
    result = _step(layer, args, cu, max(lengths), 7)
    dy = torch.randn_like(result)
    actual = (result, *torch.autograd.grad(result, tensors, dy))

    leaves = [x.detach().float().requires_grad_() for x in tensors]
    qf, kf, vf, wf, affine, gain = leaves

    def rotate(x, weight):
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.eps)
        lo, hi = (norm * weight).chunk(2, dim=-1)
        s, c = sin[:, None, :], cos[:, None, :]
        return torch.cat((lo * c - hi * s, hi * c + lo * s), dim=-1)

    qf = rotate(qf, affine[0] * gain.exp().view(8, 1))
    kf = rotate(kf, affine[1])
    parts = []
    for a, b, c in zip(*(x.split(lengths) for x in (qf, kf, vf)), strict=True):
        scores = (a.transpose(0, 1) @ b.permute(1, 2, 0)) / 8
        parts.append((scores.softmax(-1) @ c.transpose(0, 1)).transpose(0, 1))
    output = torch.cat(parts).flatten(1) @ wf.T
    expected = (output, *torch.autograd.grad(output, leaves, dy.float()))
    for value, ref, bound in zip(actual, expected, (.08, .12, .12, .12, .12, .20, .30), strict=True):
        assert (value.float() - ref).norm() < bound * ref.norm()
