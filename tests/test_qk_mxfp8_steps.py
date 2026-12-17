"""FP32 dQ handoff and fused initialization in projected square attention."""
import pytest
import torch

import rtx
from rtx._qk_mxfp8_projected import projected_attention
from rtx._qk_mxfp8_square import square_prologue
from rtx.kernels.qk_mxfp8_projection import dgrad_zero_dq, packed_output_projection_dgrad_delta


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


@pytest.mark.parametrize("head_major", [False, True])
def test_fused_scratch_meta(head_major):
    out = torch.empty(131, 8, 64, dtype=torch.bfloat16, device="meta")
    args = (out.new_empty((131, 96)), out.new_empty((96, 512)), out,
            out.new_empty((4,), dtype=torch.int32), 67)
    data, scales, delta, dq = dgrad_zero_dq(*args, head_major=head_major)
    assert data.shape == out.shape and data.dtype == torch.float8_e4m3fn
    assert scales.shape == (131, 8, 2) and scales.dtype == torch.uint8
    assert delta.shape == ((8, 131) if head_major else (131, 8))
    assert delta.dtype == torch.float32 and delta.is_contiguous()
    assert dq.shape == out.shape and dq.dtype == torch.float32


@cuda
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("head_major", [False, True])
def test_projection_zero_replay(d, head_major):
    torch.manual_seed(677)
    out = torch.randn(131, 8, d, dtype=torch.bfloat16, device="cuda")
    dy = torch.randn_like(out[:, 0])
    weight = torch.randn(d, 8 * d, device="cuda", dtype=out.dtype)
    cu = torch.tensor([0, 63, 63, 64, 131], device="cuda", dtype=torch.int32)
    args = (dy.contiguous(), weight, out, cu, 67)
    expected = packed_output_projection_dgrad_delta(*args[:3], d, cu, 67, True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dgrad_zero_dq(*args, head_major=head_major)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            payload, codes, delta, scratch = dgrad_zero_dq(*args, head_major=head_major)
        for _ in range(2):
            scratch.fill_(float("nan"))
            graph.replay()
            assert not scratch.count_nonzero()
            assert torch.equal(payload.view(torch.uint8), expected[0].view(torch.uint8))
            assert torch.equal(codes, expected[1])
            assert delta.is_contiguous()
            torch.testing.assert_close(delta.T if head_major else delta, expected[2], rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)


@cuda
@pytest.mark.parametrize("d,hk", [(128, 8), (64, 2)])
def test_projected_wide_compiled(d, hk):
    if torch.cuda.get_device_properties(0).multi_processor_count != 170:
        pytest.skip("requires 5090 packed attention")
    lengths = [512, 261, 511, 0] * 4
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    layer = rtx.RMSNormRoPEScale(8, d, initial_scale=1., output_format="mxfp8",
                                 tuning_policy=False, device="cuda")

    def step(q, k, v, w, sin, cos, schedule=6):
        qm, km = square_prologue(layer, q, k, sin, cos, cu, 512, schedule=schedule)
        return projected_attention(qm, km, v, w, cu, cu, 512, 512, mx_pv=True, mx_dv=True,
                                   mx_ds=True, qk_square=True, fused_delta=True, compact_kv=hk == 2,
                                   correction="decoded", schedule=schedule)

    compiled = torch.compile(step, fullgraph=True)
    for seed in (785, 786):
        torch.manual_seed(seed)
        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        q, k, v = (rand(sum(lengths), h, d) for h in (8, hk, hk))
        w = rand(96, 8 * d)
        phase = torch.randn(sum(lengths), d // 2, device="cuda")
        args = (q, k, v, w, phase.sin(), phase.cos())
        params = (q, k, v, w, *layer.parameters())
        dy = rand(96, sum(lengths)).detach().T

        def evaluate(fn):
            out = fn(*args)
            return (out.detach(), *torch.autograd.grad(out, params, dy))

        ref = evaluate(lambda *xs: step(*xs, schedule=1))
        for fn in (lambda *xs: step(*xs, schedule=5), step, compiled):
            for a, b in zip(evaluate(fn), ref, strict=True):
                assert a.dtype == b.dtype and torch.isfinite(a).all()
                assert (a.float() - b.float()).norm() <= .001 * b.float().norm() + 1e-5


@cuda
@pytest.mark.parametrize("state", ["input", "output"])
def test_wide_prologue_matches_bf16_handoff(state):
    torch.manual_seed(891)
    layer = rtx.RMSNormRoPEScale(8, 128, initial_scale=1., output_format="mxfp8",
                                 backward_state=state, tuning_policy=False, device="cuda")
    q = torch.randn(99, 8, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    k = torch.randn_like(q)
    phase = torch.randn(99, 64, device="cuda")
    sin, cos = phase.sin().requires_grad_(), phase.cos().requires_grad_()
    cu = torch.tensor([0, 31, 31, 64, 99], device="cuda", dtype=torch.int32)
    incoming = torch.randn(q.shape, device="cuda")

    def run(schedule):
        query, _ = square_prologue(layer, q, k, sin, cos, cu, 35, schedule=schedule)
        grad = incoming if schedule == 6 else incoming.bfloat16()
        assert query.dtype == grad.dtype
        return torch.autograd.grad(query, (q, sin, cos, *layer.parameters()), grad)

    for a, b in zip(run(6), run(1), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
