"""Private square training with both masks, GQA, loose bounds and empty offsets."""
import math
from itertools import accumulate

import pytest
import torch

import rtx
from rtx._qk_mxfp8_attention import projected_layout
from rtx._qk_mxfp8_projected import packed_projected_attention

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                          reason="requires Blackwell RTX")


def test_bounds_and_slots():
    q = torch.empty(2048, 8, 64, device="meta")
    k = torch.empty(2048, 2, 64, device="meta")
    assert projected_layout(q, k, 32, 4096, 4096)
    assert not projected_layout(q, k, 16, 127, 127)
    assert not projected_layout(q, k, 32, 4096, 4095)
    assert not projected_layout(q, k[:128], 16, 256, 256)
    assert not projected_layout(q, k, 65, 256, 256)


def _step(layer, tensors, cu, bound, causal, schedule):
    return packed_projected_attention(layer, *tensors, cu, bound, causal=causal, schedule=schedule)


@cuda
def test_reject_mismatched_schedule_or_tables():
    layer, args, cu = _data((2, 4), 2, 128)
    with pytest.raises(ValueError, match="encoder schedule"):
        _step(layer, args, cu, 4, False, 7)
    with pytest.raises(ValueError, match="FP32"):
        _step(layer, (*args[:-1], args[-1].bfloat16()), cu, 4, True, 8)
    with pytest.raises(ValueError, match="unknown"):
        _step(layer, args, cu, 4, True, 9)
    with pytest.raises(ValueError, match="GQA"):
        _step(layer, args, cu, 4, True, 4)


def _data(lengths, hk, d):
    torch.manual_seed(839)
    layer = rtx.RMSNormRoPEScale(8, d, initial_scale=1., device="cuda", output_format="mxfp8")
    with torch.no_grad():
        layer.rmsnorm_weight.uniform_(.75, 1.25)
        layer.scales.uniform_(-.25, .25)
    q, k, v = [torch.randn(sum(lengths), h, d, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for h in (8, hk, hk)]
    w = torch.eye(8 * d, device="cuda", dtype=q.dtype, requires_grad=True)
    pos = torch.randn(len(q), d // 2, device="cuda")
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    return layer, (q, k, v, w, pos.sin(), pos.cos()), cu


def _reference(layer, tensors, lengths, causal, dy):
    # Independent dense FP32 per-sequence implementation including all six gradients.
    q, k, v, w, sin, cos = tensors
    leaves = [x.detach().float().requires_grad_() for x in (q, k, v, w, *layer.parameters())]
    qf, kf, vf, wf, affine, gain = leaves

    def rotate(x, weight):
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.eps)
        lo, hi = (norm * weight).chunk(2, dim=-1)
        s, c = sin[:, None], cos[:, None]
        return torch.cat((lo * c - hi * s, hi * c + lo * s), -1)

    group = q.size(1) // k.size(1)
    qf = rotate(qf, affine[0] * gain.exp().view(8, 1))
    kf = rotate(kf, affine[1]).repeat_interleave(group, 1)
    vf = vf.repeat_interleave(group, 1)
    parts = []
    for a, b, c in zip(*(x.split(lengths) for x in (qf, kf, vf)), strict=True):
        if len(a):
            scores = (a.transpose(0, 1) @ b.permute(1, 2, 0)) / math.sqrt(q.size(-1))
            if causal:
                mask = torch.ones(len(a), len(a), device=q.device, dtype=torch.bool).triu(1)
                scores = scores.masked_fill(mask, -torch.inf)
            parts.append((scores.softmax(-1) @ c.transpose(0, 1)).transpose(0, 1))
    output = torch.cat(parts).flatten(1) @ wf.T
    return (output, *torch.autograd.grad(output, leaves, dy.float()))


@cuda
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("hk,d", [(8, 64), (2, 64), (8, 128), (2, 128)])
def test_panel_reference(causal, hk, d):
    lengths = (0, 1, 31, 32, 33, 63, 64, 127, 257)
    layer, args, cu = _data(lengths, hk, d)
    dy = torch.randn(8 * d, sum(lengths), dtype=args[0].dtype, device="cuda").T
    y = _step(layer, args, cu, 512, causal, 8)
    actual = (y, *torch.autograd.grad(y, (*args[:4], *layer.parameters()), dy))
    expected = _reference(layer, args, lengths, causal, dy)
    for value, ref, bound in zip(actual, expected, (.08, .12, .12, .12, .12, .20, .30), strict=True):
        assert value.isfinite().all() and ref.isfinite().all()
        assert (value.float() - ref).norm() < bound * ref.norm()


@cuda
@pytest.mark.parametrize("hk,d,causal", [(8, 64, False), (2, 128, True)])
def test_same_graph_new_offsets(hk, d, causal):
    lengths = (0, 1, 64, 193) * 8
    layer, args, cu = _data(lengths, hk, d)
    dy = torch.randn_like(args[0].flatten(1))

    def run(schedule):
        y = _step(layer, args, cu, 256, causal, schedule)
        return (y, *torch.autograd.grad(y, (*args[:4], *layer.parameters()), dy))

    with torch.cuda.stream(torch.cuda.Stream()):
        run(8)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = run(8)
        for offsets in (lengths, lengths[::-1], (129,) * 16 + (0,) * 16):
            cu.copy_(torch.tensor(list(accumulate(offsets, initial=0)), dtype=cu.dtype))
            dy.normal_()
            graph.replay()
            for value, ref in zip(actual, run(6), strict=True):
                assert (value.float() - ref.float()).norm() <= .001 * ref.float().norm()


@cuda
def test_compiled_gqa128():
    layer, args, cu = _data((63, 65, 0, 128), 2, 128)
    compiled = torch.compile(_step, fullgraph=True)
    dy = torch.randn_like(args[0].flatten(1))
    for causal in (True, False):
        def evaluate(step):
            y = step(layer, args, cu, 128, causal, 8)
            return (y, *torch.autograd.grad(y, (*args[:4], *layer.parameters()), dy))
        for value, ref in zip(evaluate(compiled), evaluate(_step), strict=True):
            assert (value.float() - ref.float()).norm() <= .001 * ref.float().norm()


@cuda
@pytest.mark.parametrize("length,hk,d,causal", [
    (512, 2, 64, True), (2048, 8, 64, True), (1025, 2, 128, True),
    (2048, 8, 128, True), (4096, 2, 128, False),
])
def test_long_uniform_dv_once(length, hk, d, causal):
    """Compare early dV, wide query tiles including tails, and staggered traversal with schedule 6."""
    layer, args, cu = _data((length,) * 4, hk, d)
    dy = torch.randn_like(args[0].flatten(1))

    def evaluate(schedule):
        y = _step(layer, args, cu, length, causal, schedule)
        return (y, *torch.autograd.grad(y, (*args[:4], *layer.parameters()), dy))

    for value, ref in zip(evaluate(8), evaluate(6), strict=True):
        assert value.isfinite().all() and ref.isfinite().all()
        assert (value.float() - ref.float()).norm() <= .001 * ref.float().norm()


def test_projected_contract_before_launch():
    layer = rtx.RMSNormRoPEScale(8, 64, initial_scale=1., output_format="mxfp8", device="meta")
    q = torch.empty(67, 8, 64, device="meta", dtype=torch.bfloat16)
    w = q.new_empty((512, 512))
    pos = q.new_empty((67, 32), dtype=torch.float32)
    cu = q.new_empty((4,), dtype=torch.int32)
    args = (layer, q, q, q, w, pos, pos, cu, 33)
    fn = packed_projected_attention
    with pytest.raises(TypeError, match="host"):
        fn(*args, causal=1)
    for bound in (0, 22, 8193):
        with pytest.raises(ValueError, match="bound"):
            fn(*args[:-1], bound)
    for index, bad in ((1, q[:, :4]), (2, q[:, :1]), (4, w[:, :-1]), (5, q[:, 0]),
                       (7, cu.long()), (7, cu.view(2, 2))):
        with pytest.raises(ValueError):
            fn(*args[:index], bad, *args[index+1:])
    layer.backward_state = "residual"
    with pytest.raises(ValueError, match="backward_state"):
        fn(*args)


@cuda
@pytest.mark.parametrize("state", ["input", "output"])
def test_projected_saved_state_and_partial_gradients(state):
    layer, args, cu = _data((0, 1, 31, 35), 2, 64)
    layer.backward_state = state
    layer.tuning_policy = False
    q, k, v, w, sin, cos = args
    saved = []
    def record(x):
        saved.append(x.untyped_storage().data_ptr())
        return x.detach()
    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        y = packed_projected_attention(layer, q, k, v, w[:129].detach(), sin, cos, cu, 35)
    assert y.shape == (67, 129) and y.dtype == torch.bfloat16
    assert v.data_ptr() not in saved
    assert (q.data_ptr() in saved) == (state == "input")
    # Keep two pending forwards alive and consume them independently.
    z = packed_projected_attention(layer, q, k, v, w, sin, cos, cu, 35, causal=True)
    for out in (z, y):
        grads = torch.autograd.grad(out.sum(), (q, k, v, *layer.parameters()))
        assert all(g.isfinite().all() for g in grads)


@cuda
@pytest.mark.parametrize("compiled", [False, True])
def test_projected_paired_inverse_guard(compiled):
    import os
    import subprocess
    import sys

    code = """
from tests.test_qk_mxfp8_panels import _data, _step
import sys, torch
if sys.argv[1] == "True":
    _step = torch.compile(_step, fullgraph=True)
layer, args, cu = _data((13, 21), 2, 64)
_step(layer, args, cu, 21, False, 8).sum().backward()
torch.cuda.synchronize()
print("regular backward passed", flush=True)
args[-1][-1, -1] = args[-2][-1, -1] = 0
_step(layer, args, cu, 21, False, 8).sum().backward()
torch.cuda.synchronize()
"""
    proc = subprocess.run([sys.executable, "-c", code, str(compiled)], capture_output=True,
                          env=dict(os.environ, TRITON_DEBUG="0"), timeout=180)
    assert b"regular backward passed" in proc.stdout, proc.stderr[-2000:]
    assert proc.returncode != 0 and b"device-side assert" in proc.stderr, proc.stderr[-2000:]


@cuda
def test_projected_training_step_with_saved_mlp():
    layer = rtx.MXFP8SelfAttention(512, device="cuda")
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 64, 64, 192, 256], dtype=torch.int32, device="cuda")
    angles = torch.randn(256, 32, device="cuda")
    sin, cos = angles.sin(), angles.cos()
    mlp = rtx.MXFP8MLP(512, 768, device="cuda", backward_state="mxfp8",
                       config=rtx.MXFP8MLPConfig(backward_overlap=True))
    leaves = (x, *layer.parameters(), *mlp.parameters())
    optim = torch.optim.SGD(leaves, lr=.01)
    before = layer.log_gain.detach().clone()

    def forward(x):
        y = x + layer(x, sin=sin, cos=cos, cu_seqlens=cu, max_seqlen=128)
        return y + mlp(y)

    compiled = torch.compile(forward, dynamic=False, fullgraph=True)
    for _ in range(3):
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = compiled(x)
        assert out.dtype == torch.bfloat16
        loss = out.float().square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all(t.grad is not None and t.grad.isfinite().all() for t in leaves)
        optim.step()
    assert not torch.equal(layer.log_gain, before)
