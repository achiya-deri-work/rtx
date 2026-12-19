"""Native SM120 MX QK against independent FP32 attention on the packed values."""

import math

import pytest
import torch
import triton
import triton.language as tl

import rtx
from rtx.formats.qk_mxfp8 import make_qk_mxfp8_tensor
from rtx.kernels.qk_mxfp8_attention import _wide


requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="native MX QK requires SM120",
)


@pytest.fixture(autouse=True)
def fp32_reference_precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _operand(shape, strided=False):
    data = (torch.randn(*shape, device="cuda") * 8).to(torch.float8_e4m3fn)
    codes = torch.randint(122, 126, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="cuda")
    if strided:
        data = torch.stack((data.view(torch.uint8), data.view(torch.uint8)), -1)[..., 1].view(data.dtype)
        codes = torch.stack((codes, codes), -1)[..., 1]
    logical = make_qk_mxfp8_tensor(data, codes, torch.bfloat16).requires_grad_()
    wide = (data.float().unflatten(-1, (-1, 32)) * (2.0 ** (codes.float() - 127))[..., None]).flatten(-2)
    return logical, wide.requires_grad_()


def _reference(q, k, v, causal, scale):
    group = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    s = torch.einsum("ihd,jhd->hij", q, k) * scale
    i = torch.arange(q.shape[0], device=q.device)
    j = torch.arange(k.shape[0], device=k.device)
    mask = (j[None, :] <= i[:, None] + len(k) - len(q)) if causal else torch.ones_like(s[0], dtype=torch.bool)
    s = torch.where(mask.any(-1, keepdim=True), s.masked_fill(~mask, -math.inf), 0)
    p = s.softmax(-1).masked_fill(~mask, 0)
    return torch.einsum("hij,jhd->ihd", p, v)


def _close(actual, expected):
    x, y = actual.float(), expected.float()
    assert torch.isfinite(x).all()
    delta = x - y
    assert delta.norm() <= .015 * y.norm() + 1.e-5
    if delta.numel():
        assert delta.abs().max() <= .06 * y.abs().max() + 2.e-5


@pytest.mark.parametrize("packed,causal,d,group,scale", [
    (False, False, 64, 1, None), (False, True, 128, 2, -.08),
    (True, True, 128, 4, None), (True, False, 128, 1, 0.), (True, True, 64, 4, None), (False, False, 128, 2, .8),
])
@requires_sm120
def test_forward_and_ste(packed, causal, d, group, scale):
    torch.manual_seed(1472)
    if packed:
        qlens, klens = [36, 0, 1, 9], [17, 7, 34, 0]
        qbase, kbase = (sum(qlens),), (sum(klens),)
        cuq, cuk = (torch.tensor([0, *ls], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
                    for ls in (qlens, klens))
        opts = dict(cu_seqlens_q=cuq, cu_seqlens_k=cuk, max_seqlen_q=max(qlens), max_seqlen_k=max(klens))
    else:
        qbase, kbase = (2, 39), (2, 57)
        opts = {}
    q, qr = _operand((*qbase, 2 * group, d), strided=packed)
    k, kr = _operand((*kbase, 2, d), strided=packed)
    v = torch.randn(k.shape, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    vr = v.detach().float().requires_grad_()
    alpha = 1 / math.sqrt(d) if scale is None else scale
    pieces = (zip(qr.split(qlens), kr.split(klens), vr.split(klens)) if packed else zip(qr, kr, vr))
    refs = [_reference(a, b, c, causal, alpha) for a, b, c in pieces]
    ref = torch.cat(refs) if packed else torch.stack(refs)
    plan = None
    if packed and causal and d == 128 and group == 4:
        from rtx.attention import FlashAttentionPlan, _plan_signature
        signature = _plan_signature(q, k, v, len(qlens), max(qlens), max(klens), causal, alpha, None, mx=True)
        plan = FlashAttentionPlan(signature, 0, 3)
    out = rtx.flash_attention(q, k, v, causal=causal, scale=scale, plan=plan, **opts)
    grad = torch.randn((*out.shape, 2), device="cuda", dtype=out.dtype)[..., 1]
    _close(out, ref)
    for x, y in zip(torch.autograd.grad(out, (q, k, v), grad),
                    torch.autograd.grad(ref, (qr, kr, vr), grad.float())):
        _close(x, y)
    with torch.no_grad():
        torch.testing.assert_close(rtx.flash_attention(q, k, v, causal=causal, scale=scale, **opts), out)


@requires_sm120
@pytest.mark.parametrize("state", ["output", "residual"])
def test_compiled_prologue_training(state):
    from rtx.qk_prologue import RMSNormRoPEScale

    torch.manual_seed(303)
    layer = RMSNormRoPEScale(4, 64, initial_scale=1., output_format="mxfp8", dense_layout="BSHD",
                             backward_state=state, tuning_policy=False, device="cuda")
    q, k, v = (torch.randn((2, 65, h, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for h in (4, 2, 2))
    angles = torch.randn((65, 32), device="cuda", requires_grad=True)

    def forward(q, k, v):
        a, b = layer(q, k, angles.sin(), angles.cos())
        return rtx.flash_attention(a, b, v, causal=True)

    compiled = torch.compile(forward, fullgraph=True)
    leaves = (q, k, v, *layer.parameters(), angles)
    optimizer = torch.optim.SGD(layer.parameters(), lr=.001)
    for _ in range(2):
        actual = compiled(q, k, v)
        a, b = layer(q, k, angles.sin(), angles.cos())
        ref = torch.stack([_reference(qi, ki, vi, True, .125) for qi, ki, vi in
                           zip(a.dequantize(torch.float32), b.dequantize(torch.float32), v.float())])
        grad = torch.randn_like(actual)
        _close(actual, ref)
        grads = torch.autograd.grad(actual, leaves, grad)
        for x, y in zip(grads, torch.autograd.grad(ref, leaves, grad.float())):
            _close(x, y)
        for param, dp in zip(layer.parameters(), grads[3:]):
            param.grad = dp
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


@requires_sm120
def test_capture_replays_offsets():
    torch.manual_seed(91)
    q, qr = _operand((97, 4, 64))
    k, kr = _operand((97, 2, 64))
    v = torch.randn(k.shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vr = v.detach().float().requires_grad_()
    offsets = torch.tensor([0, 33, 97], device="cuda", dtype=torch.int32)
    key_offsets = offsets.clone()
    grad = torch.randn(q.shape, device="cuda", dtype=torch.bfloat16)

    def step():
        out = rtx.flash_attention(q, k, v, causal=True, cu_seqlens_q=offsets,
                                  cu_seqlens_k=key_offsets, max_seqlen_q=97, max_seqlen_k=97)
        return out, *torch.autograd.grad(out, (q, k, v), grad)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = step()
    for qcut, kcut in ((1, 96), (0, 97), (48, 39)):
        offsets[1] = qcut
        key_offsets[1] = kcut
        graph.replay()
        ref = torch.cat((_reference(qr[:qcut], kr[:kcut], vr[:kcut], True, .125),
                         _reference(qr[qcut:], kr[kcut:], vr[kcut:], True, .125)))
        for x, y in zip(results, (ref, *torch.autograd.grad(ref, (qr, kr, vr), grad.float()))):
            _close(x, y)


@requires_sm120
def test_operator_contracts_and_saved_storage():
    from rtx._qk_mxfp8_attention import _backward_op, _forward_op

    q, _ = _operand((2, 35, 4, 64))
    k, _ = _operand((2, 37, 2, 64))
    v = torch.randn(k.shape, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    raw = (q.payload.view(torch.uint8), q.scales, k.payload.view(torch.uint8), k.scales, v.detach())
    options = (None, None, 35, 37, False, .125)
    out, maximum, inv = _forward_op(*raw, *options, True)
    do = torch.randn_like(out)
    delta = (out.float() * do.float()).sum(-1)
    for op, args in ((_forward_op, (*raw, *options, True)),
                     (_backward_op, (*raw, do, maximum, inv, delta, *options))):
        torch.library.opcheck(op, args)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        y = rtx.flash_attention(q, k, v)
    # The only wide activations retained are V and the public output. Other
    # saves are the original packed buffers and two FP32 scalars per query/head.
    assert {t.data_ptr() for t in saved if t.dtype == torch.bfloat16} == {v.data_ptr(), y.data_ptr()}
    assert {t.data_ptr() for t in saved if t.element_size() == 1} == {t.data_ptr() for t in raw[:4]}
    assert sorted(t.numel() for t in saved if t.dtype == torch.float32) == [maximum.numel()] * 2


@pytest.mark.parametrize("nq,nk", [(0, 17), (21, 0), (0, 0)])
@requires_sm120
def test_empty_operands(nq, nk):
    q, _ = _operand((1, nq, 2, 64))
    k, _ = _operand((1, nk, 1, 64))
    v = torch.empty(k.shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = rtx.flash_attention(q, k, v, causal=True)
    for x in (out, *torch.autograd.grad(out, (q, k, v), torch.ones_like(out))):
        assert x.count_nonzero() == 0


def test_meta_training_and_format_errors():
    def operand(heads):
        data = torch.empty(2, 33, heads, 64, device="meta", dtype=torch.float8_e4m3fn)
        scales = torch.empty(2, 33, heads, 2, device="meta", dtype=torch.uint8)
        return make_qk_mxfp8_tensor(data, scales, torch.bfloat16).requires_grad_()

    q, k = operand(2), operand(1)
    v = torch.empty(k.shape, device="meta", dtype=torch.bfloat16, requires_grad=True)
    out = rtx.flash_attention(q, k, v)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    grads = torch.autograd.grad(out, (q, k, v), torch.empty_like(out))
    assert [g.shape for g in grads] == [x.shape for x in (q, k, v)]
    with pytest.raises(TypeError, match="both Q and K"):
        rtx.flash_attention(q, v, v)
    with pytest.raises(NotImplementedError, match="ordinary softmax"):
        rtx.flash_attention(q, k, v, sink_logit=0.)


@pytest.mark.parametrize("d,hk", [(64, 2), (128, 8)])
@requires_sm120
def test_packed_causal_desktop_schedule(d, hk):
    from rtx._qk_mxfp8_attention import _use_packed_schedule

    if torch.cuda.get_device_properties(0).multi_processor_count != 170:
        pytest.skip("requires the 5090 packed schedule")
    torch.manual_seed(312)
    qlens = [0, 516, 1, 512] + [309 + i for i in range(12)]
    klens = [519, 0, 515, 33] + [321 - i for i in range(12)]

    def offsets(lengths):
        return torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)

    q, qr = _operand((sum(qlens), 8, d))
    k, kr = _operand((sum(klens), hk, d))
    v = torch.randn_like(kr, dtype=torch.bfloat16, requires_grad=True)
    vr = v.detach().float().requires_grad_()
    do = torch.randn_like(qr, dtype=torch.bfloat16)
    cuq, cuk = offsets(qlens), offsets(klens)
    args = dict(cu_seqlens_q=cuq, cu_seqlens_k=cuk, max_seqlen_q=520, max_seqlen_k=520, causal=True)
    assert _use_packed_schedule(q.payload, q.scales, k.payload, k.scales, v, cuq, 520, 520, True, 1. / math.sqrt(d))

    def run():
        out = rtx.flash_attention(q, k, v, **args)
        return (out, *torch.autograd.grad(out, (q, k, v), do))

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for a, b in ((qlens, klens), (qlens[::-1], klens[3:] + klens[:3])):
        cuq.copy_(offsets(a))
        cuk.copy_(offsets(b))
        graph.replay()
        ref = torch.cat([_reference(qi, ki, vi, True, d ** -.5) for qi, ki, vi in
                         zip(qr.split(a), kr.split(b), vr.split(b))])
        for x, y in zip(captured, (ref, *torch.autograd.grad(ref, (qr, kr, vr), do.float()))):
            _close(x, y)

    # The last TMA tile may be shorter than 64 keys. The following sequence
    # has independent values, even if one of its first tokens is nonfinite.
    if d == 128:
        cuq.copy_(offsets(qlens))
        cuk.copy_(offsets(klens))
        with torch.no_grad():
            expected = rtx.flash_attention(q, k, v, **args)
            # Sequence 3 has 33 keys, sequence 4 has a partial final tile.
            for seq in (3, 4):
                next_k = sum(klens[:seq + 1])
                v[next_k].fill_(float("nan"))
                actual = rtx.flash_attention(q, k, v, **args)
                first_q = sum(qlens[:seq])
                torch.testing.assert_close(actual[first_q:first_q + qlens[seq]],
                                           expected[first_q:first_q + qlens[seq]], rtol=0, atol=0)
                v[next_k].copy_(vr[next_k].to(v.dtype))

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        first, second = run(), run()
        for x, y in zip(first, second):
            torch.testing.assert_close(x, y, rtol=0., atol=0.)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@requires_sm120
@pytest.mark.parametrize("d,hk,batch,length", [(64, 2, 16, 513), (128, 8, 16, 513), (128, 8, 32, 1024)])
def test_compiled_packed_desktop_backward(d, hk, batch, length):
    from rtx.qk_prologue import RMSNormRoPEScale

    if torch.cuda.get_device_properties(0).multi_processor_count != 170:
        pytest.skip("requires the 5090 packed schedule")
    torch.manual_seed(92)
    total = batch * length
    layer = RMSNormRoPEScale(8, d, output_format="mxfp8", initial_scale=1., tuning_policy=False, device="cuda")
    q, k, v = [torch.randn((total, h, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for h in (8, hk, hk)]
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * length
    angles = torch.randn(total, d // 2, device="cuda")
    sin, cos = angles.sin(), angles.cos()
    do = torch.randn_like(q)

    def step(q, k, v):
        qm, km = layer(q, k, sin, cos)
        return rtx.flash_attention(qm, km, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                   max_seqlen_q=length, max_seqlen_k=length, causal=True)

    inputs = (q, k, v, *layer.parameters())
    y = torch.compile(step, fullgraph=True)(q, k, v)
    ref = step(q, k, v)
    for x, r in zip((y, *torch.autograd.grad(y, inputs, do)), (ref, *torch.autograd.grad(ref, inputs, do))):
        _close(x, r)


@requires_sm120
def test_packed_schedule_operator_contracts():
    from rtx._qk_mxfp8_attention import _packed_backward_op, _tma_forward

    q, _ = _operand((73, 8, 128))
    k, _ = _operand((73, 8, 128))
    v = torch.randn_like(q.payload, dtype=torch.bfloat16)
    raw = (q.payload.view(torch.uint8), q.scales, k.payload.view(torch.uint8), k.scales, v)
    cu = torch.tensor([0, 3, 73], dtype=torch.int32, device="cuda")
    scale = 1. / math.sqrt(128)
    args = (*raw, cu, cu, 70, scale, True)
    torch.library.opcheck(_tma_forward, args)
    o, m, inv = _tma_forward(*args)
    torch.library.opcheck(_packed_backward_op, (*raw, torch.randn_like(o), o, m, inv, cu, cu, 70, scale),
                          atol=.001, rtol=.01)
    torch.library.opcheck(_packed_backward_op, (*raw, torch.randn_like(o), o, m, inv, cu, cu, 70, scale, 70, True),
                          atol=.001, rtol=.01)


@pytest.mark.parametrize("batch", [16, 32])
@requires_sm120
def test_uniform_packed_desktop_backward(batch):
    from rtx._qk_mxfp8_attention import _uniform_mha, _use_packed_schedule

    if torch.cuda.get_device_properties(0).multi_processor_count != 170:
        pytest.skip("requires the 5090 packed schedule")
    torch.manual_seed(974)
    length, heads, d = 1024, 8, 128
    q, qr = _operand((batch * length, heads, d))
    k, kr = _operand(q.shape)
    v = torch.randn_like(qr, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn_like(v)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * length
    scale = 1. / math.sqrt(d)
    assert _use_packed_schedule(q.payload, q.scales, k.payload, k.scales, v, cu, length, length, True, scale)
    assert _uniform_mha(q, k, batch, length, length)
    assert not _uniform_mha(q.payload[:-1], k, batch, length, length)
    assert not _uniform_mha(q, k.payload[:-1], batch, length, length)
    assert not _uniform_mha(q, k, batch, length + 1, length)

    out = rtx.flash_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                              max_seqlen_q=length, max_seqlen_k=length, causal=True)
    gradients = torch.autograd.grad(out, (q, k, v), do)
    # Check every group and its boundaries while keeping the FP32 oracle small.
    for b in range(batch):
        rows = slice(b * length, (b + 1) * length)
        leaves = [t[rows].detach().float().requires_grad_() for t in (qr, kr, v)]
        ref = _reference(*leaves, True, scale)
        _close(out[rows], ref)
        for x, y in zip(gradients, torch.autograd.grad(ref, leaves, do[rows].float())):
            _close(x[rows], y)


@triton.jit
def _decode_rows(Q, S, OUT):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    offsets = rows[:, None] * 32 + tl.arange(0, 32)[None, :]
    values = tl.load(Q + offsets)
    scales = tl.load(S + rows)[:, None]
    tl.store(OUT + offsets, _wide(values, scales, 16, 32, True))


@requires_sm120
def test_uniform_gradient_operand_decode_all_codes():
    codes = torch.arange(256, device="cuda").to(torch.uint8)
    q = codes.view(torch.float8_e4m3fn).repeat(256).reshape(-1, 32)
    scales = codes.repeat_interleave(8)
    actual = torch.empty_like(q, dtype=torch.bfloat16)
    _decode_rows[(len(scales) // 16,)](q, scales, actual)
    scale = torch.exp2(scales.double() - 127).masked_fill(scales == 255, float("nan"))
    expected = (q.double() * scale[:, None]).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0., atol=0., equal_nan=True)


def _dp_reference_pack(x):
    blocks = x.float().unflatten(-1, (-1, 32))
    exponent = torch.ceil(torch.log2(blocks.abs().amax(-1) / 448.)).clamp_min(-126)
    payload = (blocks * torch.exp2(-exponent)[..., None]).to(torch.float8_e4m3fn)
    return payload.flatten(-2), (exponent + 127).to(torch.uint8)


def _dp_reference_decode(x):
    values, codes = _dp_reference_pack(x)
    return (values.float().unflatten(-1, (-1, 32)) * torch.exp2(codes.float() - 127)[..., None]).flatten(-2)


def _dp_reference_case(d, hk, device, backward, uniform_lengths=None):
    # Cross-attention, a fully masked prefix, an empty example, and partial tiles.
    qlens, klens = ((39, 0, 145), (33, 0, 153)) if uniform_lengths is None else (uniform_lengths, uniform_lengths)
    h = 8
    torch.manual_seed(1907)

    def rand(rows, heads):
        return torch.randn(rows, heads, d, device=device, dtype=torch.bfloat16)

    def offsets(lengths):
        return torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)

    q, k = rand(sum(qlens), h), rand(sum(klens), hk)
    v, do = rand(sum(klens), hk), rand(sum(qlens), h)
    # Distinguish scale groups, head mapping, and all-zero groups.
    v[..., ::32] *= 12
    do[..., :32] *= .125
    v[1, 0, :32] = 0
    qb, qs = _dp_reference_pack(q)
    kb, ks = _dp_reference_pack(k)
    qwide, kwide = _dp_reference_decode(q), _dp_reference_decode(k)
    vmx, domx = _dp_reference_decode(v), _dp_reference_decode(do)
    stats, expected = [], []
    q0 = k0 = 0
    for nq, nk in zip(qlens, klens):
        if nq:
            qi, ki = slice(q0, q0 + nq), slice(k0, k0 + nk)
            key, val, rounded_v = (x[ki].repeat_interleave(h // hk, 1) for x in (kwide, v.float(), vmx))
            scores = torch.einsum("ihd,jhd->ihj", qwide[qi], key) / math.sqrt(d)
            visible = torch.arange(nk, device=device)[None, :] <= torch.arange(nq, device=device)[:, None] + nk - nq
            scores = scores.masked_fill(~visible[:, None], -math.inf)
            maximum = scores.amax(-1).masked_fill(~visible.any(-1)[:, None], 0)
            weights = (scores - maximum[..., None]).exp()
            inv = weights.sum(-1).clamp_min(1).reciprocal()
            prob = weights * inv[..., None]
            out = torch.einsum("ihj,jhd->ihd", prob, val).bfloat16()
            delta = (do[qi].float() * out.float()).sum(-1)
            dp = torch.einsum("ihd,jhd->ihj", domx[qi], rounded_v)
            ds = (prob * (dp - delta[..., None])).bfloat16().float()
            dq = torch.einsum("ihj,jhd->ihd", ds, key) / math.sqrt(d)
            dk = torch.einsum("ihj,ihd->jhd", ds, qwide[qi]) / math.sqrt(d)
            dv = torch.einsum("ihj,ihd->jhd", prob.bfloat16().float(), do[qi].float())
            stats.append((out, maximum, inv))
            expected.append((dq, dk.unflatten(1, (hk, h // hk)).sum(2), dv.unflatten(1, (hk, h // hk)).sum(2)))
        q0 += nq
        k0 += nk
    out, maximum, inv = map(torch.cat, zip(*stats))
    actual = backward(qb.view(torch.uint8), qs, kb.view(torch.uint8), ks, v, do, out, maximum, inv,
                      offsets(qlens), offsets(klens), max(klens), 1. / math.sqrt(d), max(qlens), True)
    for a, ref in zip(actual, map(torch.cat, zip(*expected))):
        _close(a, ref)


@requires_sm120
@pytest.mark.parametrize("d,hk", [(128, 8), (64, 2)])
@pytest.mark.parametrize("inline_v, external_do", [(False, False), (True, False), (False, True), (True, True)])
def test_native_dp_matches_rounded_reference(d, hk, inline_v, external_do):
    from rtx._qk_mxfp8_attention import _packed_backward_op

    def backward(*args):
        payload, scales = _dp_reference_pack(args[5]) if external_do else (None, None)
        return _packed_backward_op(*args, inline_v=inline_v, do_payload=payload, do_scales=scales)

    _dp_reference_case(d, hk, "cuda", backward)


@requires_sm120
def test_uniform_native_dp_matches_rounded_reference():
    from rtx._qk_mxfp8_attention import _packed_backward_op

    _dp_reference_case(128, 8, "cuda", _packed_backward_op, (1024,) * 32)


def test_native_dp_fake_outputs():
    from rtx._qk_mxfp8_attention import _packed_backward_op

    q = torch.empty(145, 8, 64, device="meta", dtype=torch.uint8)
    k = torch.empty(153, 2, 64, device="meta", dtype=torch.uint8)
    qs, ks = (x.new_empty((*x.shape[:-1], 2)) for x in (q, k))
    v, do = (x.new_empty(x.shape, dtype=torch.bfloat16) for x in (k, q))
    maximum = do.new_empty(do.shape[:-1], dtype=torch.float32)
    cu = q.new_empty(3, dtype=torch.int32)
    outputs = _packed_backward_op(q, qs, k, ks, v, do, do, maximum, maximum, cu, cu, 100, .125, 100, True)
    assert [(x.shape, x.dtype, x.device.type) for x in outputs] == [
        (x.shape, torch.bfloat16, "meta") for x in (q, k, v)
    ]


@requires_sm120
@pytest.mark.parametrize("all_mx,fused,correction", [
    (False, False, "saved"), (True, False, "saved"), (True, True, "saved"),
    (True, True, "decoded"), (True, True, "matched"),
])
def test_projected_mx_dp_compiled_backward(all_mx, fused, correction):
    from rtx._qk_mxfp8_projected import projected_attention

    if torch.cuda.get_device_properties(0).multi_processor_count != 170:
        pytest.skip("requires the 5090 packed schedule")
    torch.manual_seed(71)
    lengths = [512, 509] * 8
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    layer = rtx.RMSNormRoPEScale(8, 64, initial_scale=1., output_format="mxfp8",
                                 tuning_policy=False, device="cuda")
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    q, k, v = (rand(sum(lengths), h, 64) for h in (8, 2, 2))
    w = rand(96, 512)
    angles = torch.randn(sum(lengths), 32, device="cuda")
    sin, cos = angles.sin(), angles.cos()

    def step(q, k, v, w):
        if all_mx:
            from rtx._qk_mxfp8_square import square_prologue
            qm, km = square_prologue(layer, q, k, sin, cos, cu, 512)
        else:
            qm, km = layer(q, k, sin, cos)
        return projected_attention(qm, km, v, w, cu, cu, 512, 512,
                                   mx_pv=all_mx, mx_dv=all_mx, mx_ds=all_mx, qk_square=all_mx,
                                   fused_delta=fused, compact_kv=fused, correction=correction,
                                   schedule=int(correction != "saved"))

    compiled = torch.compile(step, fullgraph=True)(q, k, v, w)
    eager = step(q, k, v, w)
    dy = torch.randn((96, sum(lengths)), device="cuda", dtype=torch.bfloat16).T
    params = (q, k, v, w, *layer.parameters())
    _close(compiled, eager)
    for actual, expected in zip(torch.autograd.grad(compiled, params, dy),
                                torch.autograd.grad(eager, params, dy), strict=True):
        _close(actual, expected)
