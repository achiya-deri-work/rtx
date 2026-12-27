"""Calibrated ordinary attention and forward-only inference."""
import json
import pytest
import torch
import rtx
from rtx.autotune import tune_flash_attention
from rtx.attention import FlashAttentionPlan
from tests.test_mxfp8_self_attention import cuda, _check


def test_plan_rejects_incompatible_signature():
    q = torch.empty((1, 64, 8, 64), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="incompatible"):
        rtx.flash_attention(q, q, q, plan=FlashAttentionPlan((), 0))


@cuda
@pytest.mark.parametrize("inference", [False, True])
def test_nondefault_tile_registration(inference):
    from rtx._attention_inference import forward
    from rtx.attention import _flash_forward

    inputs = tuple(torch.randn(1, n, h, 64, device="cuda", dtype=torch.bfloat16,
                               requires_grad=not inference)
                   for n, h in ((31, 4), (127, 2), (127, 2)))
    torch.library.opcheck(forward if inference else _flash_forward,
                          (*inputs, None, None, 31, 127, False, .125, 3), atol=.02, rtol=.02)


@cuda
@pytest.mark.parametrize("precision,packed,causal,hk,d", [
    (None, True, False, 8, 64), (None, False, True, 2, 128),
    ("mxfp8", True, True, 2, 64), ("mxfp8", False, False, 8, 128)])
def test_direct_attention_plan(tmp_path, precision, packed, causal, hk, d):
    torch.manual_seed(846)
    def make(h):
        shape = (512, h, d) if packed else (2, 256, h, d)
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=precision is None)
    inputs = (make(8), make(hk), make(hk))
    kw = dict(causal=causal, inference_precision=precision)
    profile = None
    if packed:
        cu = torch.tensor([0, 0, 1, 256, 512], dtype=torch.int32, device="cuda")
        profile = [(0, 1, 255, 256), (128, 128, 128, 128)]
        kw.update(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=256, max_seqlen_k=256)
    dy = torch.randn_like(inputs[0])
    def result(y):
        return (y, *torch.autograd.grad(y, inputs, dy)) if precision is None else (y,)
    reference = result(rtx.flash_attention(*inputs, **kw))
    plan = tune_flash_attention(*inputs, **kw, workload_samples=profile, autotune_cache_dir=tmp_path)
    assert plan == tune_flash_attention(*inputs, **kw, cache_only=True, autotune_cache_dir=tmp_path)
    path, = tmp_path.rglob("*.json")
    evidence = json.loads(path.read_text())
    assert evidence["metadata"]["trials"]
    assert all(t.grad is None for t in inputs)
    # Exercise the nondefault dispatcher even when no candidate clears the margin.
    for i in ((1, 2, 3) if d == 64 else (1, 2)):
        alternative = FlashAttentionPlan(plan.signature, i)
        _check(result(rtx.flash_attention(*inputs, **kw, plan=alternative)), reference, .02)
    def call(q, k, v):
        return rtx.flash_attention(q, k, v, **kw, plan=plan)
    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    _check(result(compiled(*inputs)), reference, .02)
    if packed:
        cu.copy_(torch.tensor([0, 128, 256, 256, 512], dtype=cu.dtype))
        _check(result(compiled(*inputs)), result(rtx.flash_attention(*inputs, **kw)), .02)
    with pytest.raises(ValueError, match="incompatible"):
        rtx.flash_attention(*inputs, **(kw | {"causal": not causal}), plan=plan)


def test_length_pairs_and_choices():
    from rtx.autotune.flash_attention import _choices, _plan, _profile
    from rtx.attention import _CUTE_INFERENCE_TILE
    for scale in (-1., 0., .1, .125):
        ids = _choices("inference", 64, 512, 512, 2, 8, False, False, scale=scale)
        tiles = [_plan((), i).tile for i in ids]
        assert (_CUTE_INFERENCE_TILE in tiles) == (scale == .1)
        assert len(set(tiles)) == len(tiles)
    assert _profile([(1, 3)], True, 4, 4, 2, 3, 4) == [[[1, 3], [1, 3]]]
    assert _profile([((1, 2), (3, 4))], True, 3, 7, 2, 2, 4) == [[[1, 2], [3, 4]]]
    for invalid in [[], [(1, 2)], [((1, 2), (2, 5))], [((3, 0), (3, 4))],
                    [((1, 2), (2, 4))], [((True, 2), (3, 4))]]:
        with pytest.raises(ValueError):
            _profile(invalid, True, 3, 7, 2, 2, 4)
    for causal in (False, True):
        for d in (64, 128):
            for family in ("qk", "sink", "bf16", "inference"):
                args = (family, d, 1024, 2048, 16, 8, causal)
                assert len(_choices(*args, False)) >= 2
                assert (4 in _choices(*args, True)) == (family != "inference")


@cuda
@pytest.mark.parametrize("mode,causal,d,hk", [
    ("bf16", True, 64, 2), ("bf16", False, 128, 8),
    ("inference", True, 64, 8), ("inference", False, 128, 2),
    ("zero", False, 64, 2), ("tensor", True, 128, 8),
    ("qk", True, 64, 8), ("qk", False, 128, 2), ("qk", True, 128, 2),
])
def test_cross_attention_calibration(tmp_path, mode, causal, d, hk):
    from rtx.autotune.flash_attention import _plan
    from tests.test_qk_mxfp8_attention import _operand

    torch.manual_seed(1643)
    training = mode != "inference"
    def operand(n, h):
        return torch.randn(n, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=training)
    q, k, v = operand(768, 8), operand(1024, hk), operand(1024, hk)
    if mode == "qk":
        q, k = _operand(q.shape)[0], _operand(k.shape)[0]

    def cu(values):
        return torch.tensor((0, *values), dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)

    pairs = [((0, 256, 512), (130, 382, 512)), ((511, 257, 0), (255, 257, 512))]
    cq, ck = map(cu, pairs[0])
    kw = dict(causal=causal, cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=512, max_seqlen_k=512)
    leaves = (q, k, v)
    if mode == "inference":
        kw["inference_precision"] = "mxfp8"
    elif mode == "tensor":
        sink = torch.randn(q.shape[:-1], device="cuda", requires_grad=True)
        kw["sink_logit"] = sink
        leaves += (sink,)
    elif mode == "zero":
        kw["sink_logit"] = 0.
    opts = dict(autotune_cache_dir=tmp_path, workload_samples=pairs,
                tuning_policy=rtx.AutotunePolicy.preset("thorough", calls_per_sample=1))
    plan = tune_flash_attention(q, k, v, **kw, **opts)
    assert plan == tune_flash_attention(q, k, v, **kw, **opts, cache_only=True)
    assert all(t.grad is None for t in leaves)
    data = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert data["metadata"]["trials"]
    if mode == "qk" and causal and d == 128:
        assert "8" in data["metadata"]["trials"]
    if mode == "bf16":
        assert "4" in data["metadata"]["trials"]
    if mode in ("zero", "tensor"):
        with pytest.raises(ValueError, match="incompatible"):
            rtx.flash_attention(q, k, v, **(kw | {"sink_logit": None}), plan=plan)
    dy = torch.randn(q.shape, device=q.device, dtype=q.dtype)
    def result(p):
        y = rtx.flash_attention(q, k, v, **kw, plan=p)
        return (y, *torch.autograd.grad(y, leaves, dy)) if training else (y,)
    for a, b in pairs:
        cq.copy_(cu(a))
        ck.copy_(cu(b))
        reference = result(None)
        _check(result(plan), reference, .01)
        for index in data["metadata"]["trials"]:
            _check(result(_plan(plan.signature, int(index))), reference, .01)


@cuda
def test_compiled_packed_prologue_plan(tmp_path):
    from rtx.qk_prologue import RMSNormRoPEScale
    torch.manual_seed(552)
    layer = RMSNormRoPEScale(4, 64, initial_scale=1., output_format="mxfp8", dense_layout="BSHD",
                             tuning_policy=False, device="cuda")
    q, k, v = (torch.randn((2, 125, h, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for h in (4, 2, 2))
    angle = torch.randn((125, 32), device="cuda")
    sin, cos = angle.sin(), angle.cos()
    a, b = layer(q, k, sin, cos)
    plan = tune_flash_attention(a, b, v, causal=True, autotune_cache_dir=tmp_path)
    def call(q, k, v):
        a, b = layer(q, k, sin, cos)
        return rtx.flash_attention(a, b, v, causal=True, plan=plan)
    dy = torch.randn_like(q)
    def result(y):
        return (y, *torch.autograd.grad(y, (q, k, v, *layer.parameters()), dy))
    ref = result(rtx.flash_attention(a, b, v, causal=True))
    _check(result(torch.compile(call, fullgraph=True, dynamic=False)(q, k, v)), ref, .015)


@cuda
@pytest.mark.parametrize("mode", ["inference", "bf16", "sink"])
def test_nondefault_capture_replay(mode, tmp_path):
    from rtx.autotune.flash_attention import _plan
    torch.manual_seed(326)
    train = mode != "inference"
    inputs = tuple(torch.randn((1024, h, 64), device="cuda", dtype=torch.bfloat16, requires_grad=train)
                   for h in (8, 2, 2))
    cu = torch.tensor([0, 256, 512, 1024], dtype=torch.int32, device="cuda")
    opts = dict(causal=True, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=512, max_seqlen_k=512)
    if mode == "inference":
        opts["inference_precision"] = "mxfp8"
    if mode == "sink":
        opts["sink_logit"] = 0.
    signature = tune_flash_attention(*inputs, **opts, cache_only=True, autotune_cache_dir=tmp_path).signature
    plan = _plan(signature, {"inference": 7, "bf16": 6, "sink": 4}[mode])
    dy = torch.randn_like(inputs[0])

    def run(p):
        y = rtx.flash_attention(*inputs, **opts, plan=p)
        return (y, *torch.autograd.grad(y, inputs, dy)) if train else (y,)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(plan)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run(plan)
        for edges in ([0, 0, 512, 1024], [0, 511, 513, 1024]):
            cu.copy_(torch.tensor(edges, device=cu.device, dtype=cu.dtype))
            graph.replay()
            _check(actual, run(None), .01)
