"""CuTe integration at the public projected attention boundary."""

from dataclasses import replace

import pytest
import torch

import rtx
from rtx._qk_mxfp8_schedule import PLANS
from rtx.self_attention import _plan_choices, _plan_key
from tests.test_mxfp8_self_attention import _case, _check, cuda
from tests.test_projected_attention_plans import _weights


def test_projected_portfolio():
    layer = rtx.MXFP8SelfAttention(512, device="meta")
    x = torch.empty((16384, 512), dtype=torch.bfloat16, device="meta", requires_grad=True)
    cu = torch.empty(17, dtype=torch.int32, device="meta")
    s = torch.empty(16384, 32, device="meta")
    config = layer.config
    tensors = (x, *_weights(layer), layer.qk_weight, layer.log_gain, s, s)

    def choices(ts=tensors, bound=2048, causal=False, **options):
        args = ts, cu, bound, 64, causal, 1e-5, replace(config, **options)
        ids = _plan_choices(args, _plan_key(args)[1])
        assert ids[0] == 0
        return [PLANS[i].name for i in ids if PLANS[i].cute]

    assert set(choices()) == {"cute", "combined_cute"}
    assert len(choices(causal=True)) == 4
    assert len(choices(causal=True, bound=1024)) == 2
    assert choices(qkv_projection="separate") == ["cute"]
    assert set(choices(output_storage="mxfp8")) == {"cute", "combined_cute"}
    assert not choices(output_storage="mxfp8_square")
    assert not choices(output_storage="mxfp8_residual")
    assert not choices(output_storage="mxfp8", output_backward="mxfp8")
    assert not choices(backward_state="input")
    assert not choices(tensors[:5] + (None,) + tensors[6:])
    assert not choices((*tensors[:-1], s.detach().requires_grad_()))
    args = (*tensors, x, s, s), (cu, cu), (2048, 2048), 64, False, 1e-5, config
    assert any(PLANS[i].cute for i in _plan_choices(args, _plan_key(args)[1]))


@cuda
@pytest.mark.parametrize("hk,d,causal", [(8, 64, False), (2, 64, True), (8, 128, True), (2, 128, False)])
def test_projected_gradients(hk, d, causal):
    m, x, kw = _case(hk, d, causal, rope=causal, learnable_scale=d == 64)
    norm = torch.nn.RMSNorm(512, device=x.device, dtype=x.dtype) if not causal else None
    args = m._arguments(x, **dict({"sin": None, "cos": None}, **kw))
    key, mask = _plan_key(args, norm, x)
    dy = torch.randn_like(x)

    def run(plan):
        y = m(x, **kw, checkpoint_norm=norm, residual=x, plan=plan)
        leaves = (x, *m.parameters()) + (tuple(norm.parameters()) if norm else ())
        return y, *torch.autograd.grad(y, leaves, dy)

    ref = run(None)
    for i in _plan_choices(args, mask):
        if PLANS[i].cute:
            _check(run(rtx.MXFP8AttentionPlan(key, i)), ref)


@cuda
@pytest.mark.parametrize(
    "hk,d,causal,combined,storage", [
        (8, 64, False, True, "bf16"),
        (2, 128, True, True, "bf16"),
        (2, 64, True, False, "bf16"),
        (8, 64, False, True, "mxfp8"),
        (2, 128, True, False, "mxfp8"),
    ]
)
def test_projected_replay(hk, d, causal, combined, storage):
    m, x, kw = _case(hk, d, causal)
    m.config = replace(m.config, output_storage=storage)
    if hk == 2 and combined:
        # Grouped GQA uses a single CTA per KV tile for short packs.
        kw["cu_seqlens"] = torch.arange(17, dtype=torch.int32, device=x.device) * 16
    key, mask = _plan_key(m._arguments(x, **kw), residual=x)
    index = next(
        i
        for i in _plan_choices(m._arguments(x, **kw), mask)
        if PLANS[i].cute and PLANS[i].combined == combined
    )
    plan = rtx.MXFP8AttentionPlan(key, index)
    dy = torch.randn_like(x)

    def call(x):
        return rtx.mxfp8_attention(
            x,
            *_weights(m),
            head_dim=d,
            causal=causal,
            qk_weight=m.qk_weight,
            log_gain=m.log_gain,
            **kw,
            residual=x,
            plan=plan,
            config=m.config,
        )

    compiled = torch.compile(call, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    # Keep the projection GEMM layout fixed. Inductor fuses the BF16
    # residual into dX differently for separate and joint weight matrices.
    baseline = plan._replace(
        index=next(i for i, p in enumerate(PLANS) if p.name == "combined_qkv") if combined else 0
    )
    control = torch.compile(
        lambda x: m(x, **kw, residual=x, plan=baseline),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )

    def grad(y):
        return y, *torch.autograd.grad(y, (x, *m.parameters()), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            grad(compiled(x))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = grad(compiled(x))
        for _ in range(2):
            graph.replay()
            _check(actual, grad(control(x)))
            _check(grad(call(x)), grad(m(x, **kw, residual=x)))
            kw["cu_seqlens"][1] = 1
            dy.normal_()
    stream.synchronize()


@cuda
@pytest.mark.parametrize("combined", [True, False])
def test_projected_operator(combined):
    from rtx import _mxfp8_cute as mx
    from rtx._mxfp8_cute_projected import _backward, dgrad_zero_dq
    from tests.test_mxfp8_cute import inputs

    x, cu, params = inputs(8, 64, "cuda")
    tables = [a.detach() for a in params]
    schedule = list(mx.native_plan(64)._replace(inverse=2))
    state = mx._forward(*x.detach().chunk(3, 1), cu, 136, 0, False, tables, 1e-5, schedule)
    weight = torch.randn(512, 512, device=x.device, dtype=x.dtype)
    dy = torch.randn(len(x), 512, device=x.device, dtype=x.dtype)
    y, *rest = dgrad_zero_dq(dy, weight, state[0], cu, 136, head_major=True)
    tensors = (y.view(torch.uint8), *rest)
    options = cu, state[1:], tables, 136, False, schedule, combined
    result = torch.library.opcheck(_backward, (*tensors, *options))
    assert all(value == "SUCCESS" for value in result.values())
    with pytest.raises(ValueError, match="invalid projected"):
        _backward(tensors[0], tensors[1], tensors[2].T.contiguous(), tensors[3], *options)


@cuda
@pytest.mark.parametrize("storage", ["bf16", "mxfp8"])
def test_projected_forward_only_and_frozen(storage):
    m, x, kw = _case(8, 64)
    m.config = replace(m.config, output_storage=storage)
    m.requires_grad_(False)
    for enabled in (False, True):
        with torch.set_grad_enabled(enabled):
            args = m._arguments(x, **kw)
            key, mask = _plan_key(args)
            for i in _plan_choices(args, mask):
                if PLANS[i].cute:
                    y = m(x, **kw, plan=rtx.MXFP8AttentionPlan(key, i))
                    ref = m(x, **kw)
                    _check([y], [ref])
                    if enabled:
                        dy = torch.randn_like(y)
                        _check(torch.autograd.grad(y, x, dy), torch.autograd.grad(ref, x, dy))
