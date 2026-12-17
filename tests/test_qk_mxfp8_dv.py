"""Sequence-local MX dV packing and fixed-scale replay on SM120."""

import pytest
import torch
from torch.nn import functional as F

from rtx._qk_mxfp8_attention import _forward_op, _packed_backward_op


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="native MX dV requires SM120",
)


@pytest.fixture(autouse=True)
def fp32_reference_precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _offsets(lengths):
    return torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)


def _operand(tokens, heads, d):
    values = torch.randn((tokens, heads, d), device="cuda").mul(128).clamp(-448, 448)
    payload = values.to(torch.float8_e4m3fn)
    scales = torch.randint(119, 122, (tokens, heads, d // 32), device="cuda", dtype=torch.uint8)
    wide = payload.float() * torch.exp2(scales.float() - 127.).repeat_interleave(32, dim=-1)
    return payload.view(torch.uint8), scales, wide


def _square_dout(dout, lengths):
    payload, scales = [], []
    d = dout.shape[-1]
    for seq in dout.split(lengths):
        if seq.numel() == 0:
            continue
        groups = F.pad(seq.float(), (0, 0, 0, 0, 0, (-len(seq)) % 32))
        groups = groups.reshape(-1, 32, seq.shape[1], d // 32, 32)
        maximum = groups.abs().amax(dim=(1, 4))
        exponent = (maximum / 448.).log2().ceil().clamp(min=-126.)
        scaled = (groups * torch.exp2(-exponent)[:, None, :, :, None]).reshape(-1, seq.shape[1], d)
        payload.append(scaled[:len(seq)].to(torch.float8_e4m3fn))
        codes = (exponent + 127.).to(torch.uint8)
        scales.append(codes.repeat_interleave(32, dim=0)[:len(seq)])
    return torch.cat(payload).contiguous(), torch.cat(scales).contiguous()


def _decode_square(payload, scales):
    return payload.float() * torch.exp2(scales.float() - 127.).repeat_interleave(32, dim=-1)


def _causal_probabilities(q, k):
    score = torch.einsum("ihd,jhd->hij", q, k) * q.shape[-1] ** -.5
    i = torch.arange(len(q), device=q.device)[:, None]
    j = torch.arange(len(k), device=q.device)[None, :]
    visible = j <= i + len(k) - len(q)
    score = torch.where(visible.any(dim=-1, keepdim=True), score.masked_fill(~visible, -torch.inf), 0.)
    return score.softmax(dim=-1).masked_fill(~visible, 0.)


def _reference(q, k, v, dout, square, square_scales, qlen, klen):
    group = q.shape[1] // k.shape[1]
    dq, dk, dv = [], [], []
    for a, b, c, g, g_mx, g_scales in zip(
        q.split(qlen), k.split(klen), v.split(klen), dout.split(qlen), square.split(qlen), square_scales.split(qlen),
    ):
        kb = b.repeat_interleave(group, dim=1)
        vb = c.float().repeat_interleave(group, dim=1)
        p = _causal_probabilities(a, kb)
        out = torch.einsum("hij,jhd->ihd", p, vb)
        delta = (out * g.float()).sum(dim=-1).transpose(0, 1)
        dp = torch.einsum("ihd,jhd->hij", g.float(), vb)
        ds = p * (dp - delta[:, :, None])
        p_mx = (p * 256.).to(torch.float8_e4m3fn).float() / 256.
        g_wide = _decode_square(g_mx, g_scales)
        da = torch.einsum("hij,jhd->ihd", ds, kb) * q.shape[-1] ** -.5
        db = torch.einsum("hij,ihd->jhd", ds, a) * q.shape[-1] ** -.5
        dc = torch.einsum("hij,ihd->jhd", p_mx, g_wide)
        dq.append(da)
        dk.append(db.unflatten(1, (k.shape[1], group)).sum(dim=2))
        dv.append(dc.unflatten(1, (k.shape[1], group)).sum(dim=2))
    return tuple(torch.cat(gs) for gs in (dq, dk, dv))


def _close(actual, expected):
    assert torch.isfinite(actual).all()
    error = actual.float() - expected
    assert error.norm() <= .01 * expected.norm() + 1.e-5
    assert error.abs().max() <= .035 * expected.abs().max() + 2.e-5


@pytest.mark.parametrize("d,h,hk", [(64, 8, 2), (128, 4, 4)])
def test_mx_dv_square_and_replay_oracle(d, h, hk):
    torch.manual_seed(522)
    qlen, klen = [0, 31, 32, 33, 1, 67], [37, 33, 32, 31, 0, 62]
    q, qs, qw = _operand(sum(qlen), h, d)
    k, ks, kw = _operand(sum(klen), hk, d)
    v = torch.randn_like(kw, dtype=torch.bfloat16)
    dout = torch.randn_like(qw, dtype=torch.bfloat16)
    dout[31, :, 32:].mul_(2. ** 12)
    cuq, cuk = _offsets(qlen), _offsets(klen)
    scale = d ** -.5
    out, maximum, inv = _forward_op(q, qs, k, ks, v, cuq, cuk, max(qlen), max(klen), True, scale, True)
    args = (q, qs, k, ks, v, dout, out, maximum, inv, cuq, cuk, max(klen), scale, max(qlen))
    square, scales = _square_dout(dout, qlen)
    expected = _reference(qw, kw, v, dout, square, scales, qlen, klen)
    separate = _packed_backward_op(*args, mx_dv=True)
    prepacked = _packed_backward_op(*args, do_payload=square, do_scales=scales, do_square=True, mx_dv=True)
    for actual in (separate, prepacked):
        for grad, ref in zip(actual, expected):
            _close(grad, ref)
    torch.testing.assert_close(separate[2], prepacked[2], rtol=0., atol=0.)

    dout[31, :, 32:].zero_()
    after = _packed_backward_op(*args, mx_dv=True)[2]
    # The extreme gradient was in a different packed sequence.
    torch.testing.assert_close(after[:sum(klen[:2])], separate[2][:sum(klen[:2])], rtol=0., atol=0.)


def test_mx_dv_graph_replays_changed_query_boundaries():
    torch.manual_seed(244)
    d, h, hk = 64, 4, 2
    qlen, klen = [33, 0, 35], [35, 33, 19]
    max_q, max_k = sum(qlen), max(klen)
    q, qs, qw = _operand(sum(qlen), h, d)
    k, ks, kw = _operand(sum(klen), hk, d)
    v = torch.randn_like(kw, dtype=torch.bfloat16)
    dout = torch.randn_like(qw, dtype=torch.bfloat16)
    cuq, cuk = _offsets(qlen), _offsets(klen)
    scale = d ** -.5

    def step():
        out, maximum, inv = _forward_op(q, qs, k, ks, v, cuq, cuk, max_q, max_k, True, scale, True)
        return _packed_backward_op(q, qs, k, ks, v, dout, out, maximum, inv, cuq, cuk, max_k, scale, max_q, mx_dv=True)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grads = step()
    for lengths in (qlen, [31, 1, 36], [0, 65, 3]):
        cuq.copy_(_offsets(lengths))
        graph.replay()
        square, scales = _square_dout(dout, lengths)
        expected = _reference(qw, kw, v, dout, square, scales, lengths, klen)
        for grad, ref in zip(grads, expected):
            _close(grad, ref)


def test_fixed_probability_underflow_is_local_to_dv():
    d = 64
    q = torch.zeros((1, 1, d), device="cuda")
    k = torch.zeros((2, 1, d), device="cuda")
    q[0, 0, 0] = 1.
    k[1, 0, 0] = -13.
    q, k = (raw.to(torch.float8_e4m3fn).view(torch.uint8) for raw in (q, k))
    qs, ks = (torch.full((*raw.shape[:-1], d // 32), 127, device="cuda", dtype=torch.uint8) for raw in (q, k))
    v = torch.zeros_like(k, dtype=torch.bfloat16)
    v[1].fill_(1.)
    dout = torch.ones_like(q, dtype=torch.bfloat16)
    cuq, cuk = _offsets([1]), _offsets([2])
    out, maximum, inv = _forward_op(q, qs, k, ks, v, cuq, cuk, 1, 2, True, 1., True)
    _, dk, dv = _packed_backward_op(
        q, qs, k, ks, v, dout, out, maximum, inv, cuq, cuk, 2, 1., 1, mx_dv=True,
    )
    # exp(-13) falls below half of the smallest E4M3 subnormal at scale 2^-8.
    torch.testing.assert_close(dv[:1], dout, rtol=0., atol=0.)
    assert dv[1].count_nonzero() == 0
    assert dk[1, 0, 0] > 0


def test_gqa_square_all_dv_uses_both_token_scale_groups():
    torch.manual_seed(917)
    lengths = [31, 33, 0, 67]
    d, h, hk = 64, 8, 2
    _, _, qw = _operand(sum(lengths), h, d)
    _, _, kw = _operand(sum(lengths), hk, d)
    q, qs = _square_dout(qw, lengths)
    k, ks = _square_dout(kw, lengths)
    qw = q.float() * torch.exp2(qs.float() - 127.).repeat_interleave(32, dim=-1)
    kw = k.float() * torch.exp2(ks.float() - 127.).repeat_interleave(32, dim=-1)
    q, k = q.view(torch.uint8), k.view(torch.uint8)
    v = torch.randn_like(kw, dtype=torch.bfloat16)
    v_payload, v_scales = _square_dout(v, lengths)
    dout = torch.randn_like(qw, dtype=torch.bfloat16)
    dout[-35:].mul_(256.)
    payload, scales = _square_dout(dout, lengths)
    offsets = _offsets(lengths)
    bound, scale = max(lengths), d ** -.5
    out, maximum, inv = _forward_op(q, qs, k, ks, v, offsets, offsets, bound, bound, True, scale, True)
    _, _, expected = _reference(qw, kw, v, dout, payload, scales, lengths, lengths)
    _, _, actual = _packed_backward_op(
        q, qs, k, ks, v, dout, out, maximum, inv, offsets, offsets, bound, scale, bound,
        mx_dp=True, do_payload=payload, do_scales=scales, do_square=True,
        v_payload=v_payload, v_scales=v_scales, mx_ds=True, mx_dv=True, qk_square=True,
    )
    _close(actual, expected)


def _square_gradient_reference(q, k, v, dout, delta, qlen, klen, matched=False, directional=False):
    group = q.shape[1] // k.shape[1]
    scale = q.shape[-1] ** -.5
    dq, dk, dv = [], [], []
    for a, b, c, g, row_delta in zip(
        q.split(qlen), k.split(klen), v.split(klen), dout.split(qlen), delta.split(qlen), strict=True,
    ):
        if not len(a) or not len(b):
            dq.append(torch.zeros_like(a))
            dk.append(torch.zeros_like(b))
            dv.append(torch.zeros_like(c))
            continue
        kb = b.repeat_interleave(group, dim=1)
        vb = c.repeat_interleave(group, dim=1)
        p = _causal_probabilities(a, kb)
        dp = torch.einsum("ihd,jhd->hij", g, vb)
        correction = (p * dp).sum(-1) if matched else row_delta.T
        ds = p * (dp - correction[..., None])
        if directional:
            def quant(x):
                length = x.shape[-1]
                groups = F.pad(x, (0, -length % 32)).unflatten(-1, (-1, 32))
                exponent = (groups.abs().amax(-1, keepdim=True) / 448.).log2().ceil().clamp_min(-126)
                scaled = (groups / exponent.exp2()).to(torch.float8_e4m3fn)
                return (scaled.float() * exponent.exp2()).flatten(-2)[..., :length]
            ds_q, ds_k = quant(ds), quant(ds.mT).mT
        else:
            ds = ds.transpose(0, 1)
            ds_payload, ds_scales = _square_dout(F.pad(ds, (0, -len(b) % 32)), [len(a)])
            ds_q = ds_k = _decode_square(ds_payload, ds_scales)[..., :len(b)].transpose(0, 1)
        p_mx = (p * 256.).to(torch.float8_e4m3fn).float() / 256.
        dq.append(torch.einsum("hij,jhd->ihd", ds_q, kb) * scale)
        dk_heads = torch.einsum("hij,ihd->jhd", ds_k, a) * scale
        dv_heads = torch.einsum("hij,ihd->jhd", p_mx, g)
        dk.append(dk_heads.unflatten(1, (k.shape[1], group)).sum(dim=2))
        dv.append(dv_heads.unflatten(1, (k.shape[1], group)).sum(dim=2))
    return tuple(torch.cat(grads) for grads in (dq, dk, dv))


@pytest.mark.parametrize("matched,directional,schedule", [
    (False, False, 0), (True, False, 0), (False, True, 0),
    (False, False, 1), (False, False, 2), (False, False, 3),
    (False, False, "half"),
])
def test_gqa_compact_kv_matches_fp32_and_resets_on_replay(matched, directional, schedule):
    torch.manual_seed(9771)
    qlen, klen = [0, 31, 65, 33, 1, 130], [33, 3, 95, 0, 68, 127]
    h, hk, d = 8, 2, 64
    q = torch.randn((sum(qlen), h, d), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((sum(klen), hk, d), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    dout = torch.randn_like(q)
    half = schedule == "half"
    if not half:
        dout[63:96].mul_(128.)
    q_payload, q_scales = _square_dout(q, qlen)
    k_payload, k_scales = _square_dout(k, klen)
    v_payload, v_scales = _square_dout(v, klen)
    do_payload, do_scales = _square_dout(dout, qlen)
    cuq, cuk = _offsets(qlen), _offsets(klen)
    scale = d ** -.5
    qk = q_payload.view(torch.uint8), q_scales, k_payload.view(torch.uint8), k_scales
    out, maximum, inv = _forward_op(*qk, v, cuq, cuk, max(qlen), max(klen), True, scale, True)
    delta = (out.float() * dout.float()).sum(-1)
    expected = _square_gradient_reference(
        _decode_square(q_payload, q_scales), _decode_square(k_payload, k_scales),
        _decode_square(v_payload, v_scales), _decode_square(do_payload, do_scales), delta, qlen, klen, matched, directional,
    )

    def backward(wide_dout, prepared_delta):
        return _packed_backward_op(
            *qk, v, wide_dout, out, maximum, inv, cuq, cuk, max(klen), scale, max(qlen),
            mx_dp=True, do_payload=do_payload, do_scales=do_scales, do_square=True,
            v_payload=v_payload, v_scales=v_scales, mx_ds=True, mx_dv=True, qk_square=True,
            prepared_delta=None if matched else prepared_delta, compact_kv=True,
            match_delta=matched, directional_ds=directional, schedule=1 if half else schedule, half_dq=half,
        )

    variants = [backward(None, delta)]
    if not half:
        variants.append(backward(dout, None))
    for grads in variants:
        for grad, ref in zip(grads, expected, strict=True):
            assert grad.dtype == torch.bfloat16
            _close(grad, ref)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grads = backward(None, delta)
    for _ in range(2):
        graph.replay()
        for grad, ref in zip(grads, expected, strict=True):
            _close(grad, ref)
        assert grads[0][sum(qlen[:3]):sum(qlen[:4])].count_nonzero() == 0
        for grad in grads[1:]:
            assert grad[:klen[0]].count_nonzero() == 0


@pytest.mark.parametrize("schedule,matched", [(1, False), (2, False), (4, False), (1, True)])
def test_mha_scale_reuse_and_matched_pass(schedule, matched):
    from rtx._qk_mxfp8_pv import mx_pv_forward

    torch.manual_seed(4515)
    lengths = [31, 0, 1, 65, 192]
    cu = _offsets(lengths)
    d = 128
    q, k, v, do = [torch.randn(sum(lengths), 2, d, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    packs = [_square_dout(x, lengths) for x in (q, k, v, do)]
    (qb, qs), (kb, ks), (vb, vs), (db, dos) = packs
    qk = qb.view(torch.uint8), qs, kb.view(torch.uint8), ks
    args = (cu, cu, max(lengths), max(lengths), d ** -.5)
    out, maximum, inv = mx_pv_forward(*qk, v, *args, packed_v=(vb, vs))
    delta = (out.float() * _decode_square(db, dos)).sum(-1)
    expected = _square_gradient_reference(
        *(_decode_square(*pair) for pair in packs), delta, lengths, lengths, matched=matched,
    )
    actual = _packed_backward_op(
        *qk, v, None, out, maximum, inv, cu, cu, max(lengths), d ** -.5, max(lengths),
        mx_dp=True, do_payload=db, do_scales=dos, do_square=True, v_payload=vb,
        v_scales=vs, mx_ds=True, mx_dv=True, qk_square=True,
        prepared_delta=None if matched else delta, match_delta=matched, schedule=schedule,
    )
    for grad, reference in zip(actual, expected, strict=True):
        _close(grad, reference)
    if matched:
        assert not actual[0][31].count_nonzero()


def test_fixed_half_dq_range_limit():
    """A two-key, nonsaturated softmax can exceed the fixed 512x dQ range."""
    q = torch.zeros(2, 1, 64, device="cuda", dtype=torch.bfloat16)
    k, v, do = (torch.zeros_like(q) for _ in range(3))
    k[:, 0, 0] = torch.tensor([-8., 8.], device="cuda")
    v[:, 0, 0] = torch.tensor([-1., 1.], device="cuda")
    do[1, 0, 0] = 128.
    lengths = [2]
    (qb, qs), (kb, ks), (vb, vs), (db, dos) = [_square_dout(x, lengths) for x in (q, k, v, do)]
    cu = _offsets(lengths)
    out = torch.zeros_like(q)
    maximum = torch.zeros(2, 1, device="cuda")
    inv = torch.tensor([[1.], [.5]], device="cuda")
    def compute(half):
        return _packed_backward_op(
            qb.view(torch.uint8), qs, kb.view(torch.uint8), ks, v, None, out, maximum, inv,
            cu, cu, 2, .125, 2, mx_dp=True, do_payload=db, do_scales=dos, do_square=True,
            v_payload=vb, v_scales=vs, mx_ds=True, mx_dv=True, qk_square=True,
            prepared_delta=maximum, schedule=1, half_dq=half,
        )[0]
    assert compute(False)[1, 0, 0].item() == 128.
    assert torch.isinf(compute(True)[1, 0, 0])


@pytest.mark.parametrize("schedule", [3, 4])
def test_8k_local_panel_order_preserves_all_sequences(schedule):
    """Exercise every worker group with distinct data and no quadratic oracle."""
    from rtx._qk_mxfp8_pv import mx_pv_forward

    torch.manual_seed(493)
    lengths = [8192] * 4
    cu = _offsets(lengths)
    shape = (sum(lengths), 8, 128)
    scale = shape[-1] ** -.5
    v = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    (qb, qs), (kb, ks), (db, dos) = [_square_dout(torch.randn_like(v), lengths) for _ in range(3)]
    vb, vs = _square_dout(v, lengths)
    qk = qb.view(torch.uint8), qs, kb.view(torch.uint8), ks
    out, maximum, inv = mx_pv_forward(*qk, v, cu, cu, 8192, 8192, scale, packed_v=(vb, vs))
    delta = (out.float() * _decode_square(db, dos)).sum(-1)

    def backward(schedule):
        return _packed_backward_op(
            *qk, v, None, out, maximum, inv, cu, cu, 8192, scale, 8192,
            mx_dp=True, do_payload=db, do_scales=dos, do_square=True, v_payload=vb,
            v_scales=vs, mx_ds=True, mx_dv=True, qk_square=True,
            prepared_delta=delta, schedule=schedule,
        )

    dq, dk, dv = backward(1)
    local_q, local_k, local_v = backward(schedule)
    # Only the order of FP32 atomics into dQ may vary.
    assert torch.equal(local_k, dk) and torch.equal(local_v, dv)
    for actual, expected in zip(local_q.split(lengths), dq.split(lengths), strict=True):
        assert (actual.float() - expected.float()).norm() < 1e-3 * expected.float().norm()
