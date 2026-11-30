"""Analytic softmax and GQA cases that a tensor-wide relative norm can miss."""

import math

import pytest
import torch

from rtx import flash_attention


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


def _vector_rows(first, second=None):
    rows = torch.zeros((len(first), 1, 1, 64), device="cuda", dtype=torch.bfloat16)
    rows[:, 0, 0, 0] = torch.tensor(first, device="cuda", dtype=torch.bfloat16)
    if second is not None:
        rows[:, 0, 0, 1] = torch.tensor(second, device="cuda", dtype=torch.bfloat16)
    return rows.requires_grad_()


@pytest.mark.parametrize(("kv_heads", "causal"), [(2, True), (2, False), (8, False)])
def test_medium_packed_forward_replays_visible_key_means(kv_heads, causal):
    # QK is zero, so each head reads the mean of its visible keys. This
    # gives an independent row-wise oracle even when offsets change in a graph.
    from itertools import accumulate

    lengths = [2048, 128] * 8
    total = sum(lengths)
    q = torch.zeros((total, 8, 128), dtype=torch.bfloat16, device="cuda")
    k = q.new_zeros((total, kv_heads, 128))
    rng = torch.Generator(device=q.device).manual_seed(1087)
    values = torch.randn(total, kv_heads, device=q.device, generator=rng).bfloat16()
    v = values.unsqueeze(-1).expand_as(k).contiguous()

    def offsets(rows):
        return torch.tensor(list(accumulate(rows, initial=0)), device=q.device, dtype=torch.int32)

    cuq, cuk = offsets(lengths), offsets(lengths)
    def forward():
        return flash_attention(q, k, v, cu_seqlens_q=cuq, cu_seqlens_k=cuk,
                               max_seqlen_q=2048, max_seqlen_k=2048, causal=causal)

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward()
    for q_lengths, k_lengths in ((lengths, lengths), ([2048, 0, 2048, 256]*4, [0, 2048, 256, 2048]*4)):
        cuq.copy_(offsets(q_lengths))
        cuk.copy_(offsets(k_lengths))
        out.fill_(torch.nan)
        graph.replay()
        expected_rows = []
        for nq, nk, segment in zip(q_lengths, k_lengths, values.split(k_lengths), strict=True):
            prefix = torch.cat((values.new_zeros((1, kv_heads)).float(), segment.float().cumsum(0)))
            visible = ((torch.arange(nq, device=q.device) + 1 + nk - nq).clamp(0, nk) if causal
                       else torch.full((nq,), nk, device=q.device, dtype=torch.long))
            expected_rows.append(prefix[visible] / visible.clamp_min(1).unsqueeze(1))
        expected = torch.cat(expected_rows).repeat_interleave(8 // kv_heads, dim=1).unsqueeze(-1)
        torch.testing.assert_close(out.float(), expected.expand_as(out), atol=2e-4, rtol=0.015)


def test_single_key_recovers_each_saturated_gradient():
    # Every batch has one real key and a zero-valued sink. With q=k=v=e0,
    # the output is p*e0 and the two logit derivatives are +/-p*(1-p).
    gaps = (-80.0, 0.0, 8.0)
    q, k, v = [_vector_rows([1.0] * len(gaps)) for _ in range(3)]
    sink = torch.tensor([1.0 - g for g in gaps], device=q.device).view(-1, 1, 1).requires_grad_()
    out = flash_attention(q, k, v, scale=1.0, sink_logit=sink)
    dq, dk, dv, ds = torch.autograd.grad(out[..., 0].sum(), (q, k, v, sink))

    # Evaluate the two tails independently in double precision. 1-p rounds
    # to zero in finite precision for sufficiently weak sinks.
    real = [1.0 / (1.0 + math.exp(-g)) for g in gaps]
    virtual = [1.0 / (1.0 + math.exp(g)) for g in gaps]
    deriv = [r * s for r, s in zip(real, virtual)]
    actual = torch.stack([t[:, 0, 0, 0].float() for t in (out, dq, dk, dv)] + [ds.flatten()])
    expected = actual.new_tensor([real, deriv, deriv, real, [-x for x in deriv]])
    # All selected values, including the exp(-80) tail, are normal BF16.
    # A per-element gate catches a lost gradient despite order-one neighbors.
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0)


def test_single_key_orthogonal_upstream_has_zero_logit_gradients():
    # The output lies on the line p*[1,3]. The chosen upstream [3,-1] is
    # orthogonal for every p. Rounding each output lane to BF16 can break
    # this identity if the rounded activation is reused as the softmax delta.
    q, k, v = _vector_rows([1.0]), _vector_rows([1.0]), _vector_rows([1.0], [3.0])
    sink = torch.full((1, 1, 1), 1.0 + math.log(2.0), device=q.device, requires_grad=True)
    out = flash_attention(q, k, v, scale=1.0, sink_logit=sink)
    loss = (3.0 * out[..., 0].float() - out[..., 1].float()).sum()
    dq, dk, dv, ds = torch.autograd.grad(loss, (q, k, v, sink))
    torch.testing.assert_close(dv.flatten()[:2].float(), dv.new_tensor([1.0, -1 / 3]).float(),
                               rtol=0.01, atol=0)
    maximum = torch.stack([x.float().abs().max() for x in (dq, dk, ds)])
    # Both terms in the FP32 reduction have magnitude one. This allows
    # several FP32 rounding units while detecting BF16 cancellation error.
    torch.testing.assert_close(maximum, torch.zeros_like(maximum), rtol=0, atol=2e-6)


def test_large_equal_logits_keep_half_mass_in_backward():
    # Both logits are exactly 2**24, and the result is exactly V/2.
    # Adding log(2) to that absolute logit cannot be represented in FP32.
    # The true gradients follow from the probabilities [1/2, 1/2].
    q, k, v = _vector_rows([4096.0]), _vector_rows([4096.0]), _vector_rows([1.0])
    sink = torch.full((1, 1, 1), float(2**24), device=q.device, requires_grad=True)
    out = flash_attention(q, k, v, scale=1.0, sink_logit=sink)
    dq, dk, dv, ds = torch.autograd.grad(out[..., 0].sum(), (q, k, v, sink))
    actual = torch.stack([t.flatten()[0].float() for t in (out, dq, dk, dv, ds)])
    expected = actual.new_tensor([0.5, 1024.0, 1024.0, 0.5, -0.25])
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0)


@pytest.mark.parametrize("sink", [None, 0.0])
def test_three_query_heads_per_kv_head_and_one_visible_key(sink):
    # Batch 0 has 65 queries and one key, so bottom-right masking leaves
    # exactly row 64 visible. Batch 1 has one query and zero keys.
    q = torch.zeros((66, 6, 64), dtype=torch.bfloat16, device="cuda")
    k = q.new_zeros((1, 2, 64))
    v = torch.zeros_like(k)
    q[..., 0] = 1
    k[..., 1] = 2
    v[0, :, 0] = v.new_tensor([1, 2])
    inputs = tuple(t.requires_grad_() for t in (q, k, v))
    out = flash_attention(*inputs, causal=True, scale=1.0, sink_logit=sink,
                          cu_seqlens_q=torch.tensor([0, 65, 66], dtype=torch.int32, device=q.device),
                          cu_seqlens_k=torch.tensor([0, 1, 1], dtype=torch.int32, device=q.device))
    dout = torch.zeros_like(out)
    weights = torch.arange(1, 7, dtype=q.dtype, device=q.device)
    dout[..., 0] = weights
    dq, dk, dv = torch.autograd.grad(out, inputs, dout)

    p = 1.0 if sink is None else 0.5
    value = q.new_tensor([1, 1, 1, 2, 2, 2])
    group_sums = q.new_tensor([6, 15])
    expected = [torch.zeros_like(t) for t in (out, dq, dk, dv)]
    expected[0][64, :, 0] = p * value
    expected[1][64, :, 1] = 2 * p * (1 - p) * value * weights
    expected[2][0, :, 0] = p * (1 - p) * q.new_tensor([1, 2]) * group_sums
    expected[3][0, :, 0] = p * group_sums
    # Inputs, probabilities, all partials, and final sums are binary-exact.
    for a, e in zip((out, dq, dk, dv), expected):
        torch.testing.assert_close(a, e, rtol=0, atol=0)


@pytest.mark.parametrize("tied", [False, True])
def test_disabled_sink_two_real_keys_preserve_softmax_derivative(tied):
    # One independent scalar feature controls the two logits. Only key 0
    # carries a value. The score derivatives must be equal and opposite.
    q = _vector_rows([4096.0 if tied else 1.0])
    k = q.new_zeros((1, 2, 1, 64))
    k[0, :, 0, 0] = k.new_tensor([4096, 4096] if tied else [1, -7])
    k.requires_grad_()
    v = torch.zeros_like(k)
    v[0, 0, 0, 0] = 1
    v.requires_grad_()
    sink = torch.full((1, 1, 1), -math.inf, device=q.device, requires_grad=True)
    out = flash_attention(q, k, v, scale=1.0, sink_logit=sink)
    dq, dk, dv, ds = torch.autograd.grad(out[..., 0].sum(), (q, k, v, sink))
    p1 = 0.5 if tied else 1 / (1 + math.exp(8))
    p0 = 1 - p1
    zgrad = p0 * p1
    kg = zgrad * (4096 if tied else 1)
    actual = torch.stack([out.flatten()[0], dq.flatten()[0], *dk[0, :, 0, 0],
                          *dv[0, :, 0, 0], ds.flatten()[0]]).float()
    expected = actual.new_tensor([p0, 0 if tied else 8 * zgrad, kg, -kg, p0, p1, 0])
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0)


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("deterministic", [False, True])
def test_long_packed_sink_gradient_replay(d, deterministic):
    from test_fa4_attention import _compare, _reference

    # One query reduces across many KV tiles; in the other sequence only
    # the final query sees a single real key. These share one packed launch.
    nq, nk = 4097, 514
    q = torch.zeros(nq, 2, d, device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros(nk, 1, d)
    v = torch.zeros_like(k)
    q[..., 0] = 1.0
    k[::2, :, 0] = -7.0
    k[1::2, :, 0] = 1.0
    v[1::2, :, 0] = 1.0
    sink = torch.full(q.shape[:-1], -7.0, device=q.device)
    tensors = tuple(t.requires_grad_() for t in (q, k, v, sink))
    do = torch.zeros_like(q)
    do[..., 0] = 1.0
    cq = torch.tensor([0, 1, nq], dtype=torch.int32, device=q.device)
    ck = torch.tensor([0, 513, nk], dtype=torch.int32, device=q.device)

    def step():
        out = flash_attention(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck,
                              max_seqlen_q=4096, max_seqlen_k=513,
                              causal=True, scale=1.0, sink_logit=sink)
        return out, *torch.autograd.grad(out, tensors, do)

    old = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(deterministic)
    try:
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step()
        for first_q, first_k in ((1, 513), (65, 448)):
            cq[1] = first_q
            ck[1] = first_k
            graph.replay()
            refs = [t.detach().float().requires_grad_() for t in tensors]
            ref = _reference(*refs[:3], [first_q, nq - first_q], [first_k, nk - first_k],
                             True, 1.0, refs[3])
            _compare(captured, (ref, *torch.autograd.grad(ref, refs, do.float())))
            invisible = max(0, (nq - first_q) - (nk - first_k))
            for t in (captured[0], captured[1], captured[4]):
                assert torch.count_nonzero(t[first_q:first_q + invisible]) == 0
            if first_q == 1:
                # A weak sink still contributes when the BF16 output rounds to one.
                p = 1.0 / (1.0 + math.exp(-8))
                torch.testing.assert_close(captured[1][-1, :, 0].float(),
                                           q.new_full((2,), p * (1 - p)).float(), atol=0, rtol=0.01)
            if deterministic:
                previous = tuple(t.clone() for t in captured)
                graph.replay()
                assert all(torch.equal(a, b) for a, b in zip(previous, captured, strict=True))
    finally:
        torch.set_deterministic_debug_mode(old)
