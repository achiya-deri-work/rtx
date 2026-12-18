"""Q/K backward correction bytes must leave the attention operands untouched."""
import pytest
import torch

from tests.test_qk_prologue import _grads, _inputs, _reference, _run, _upstream, device


@pytest.mark.parametrize("width,layout", [(32, "THD"), (64, "BHSD"), (128, "BSHD")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_residual(device, width, layout, dtype):
    leaves = _inputs(width, dtype, layout, device)
    exact = _reference(leaves, layout)
    dy = _upstream(exact, dtype)
    expected = _grads(exact, leaves, dy)
    output = _run(leaves, layout, output_format="mxfp8")
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda v: (saved.append(v), v)[1], lambda v: v):
        refined = _run(leaves, layout, output_format="mxfp8", backward_state="residual")
    for orig, new, src in zip(output, refined, leaves[:2]):
        assert torch.equal(orig.payload.view(torch.uint8), new.payload.view(torch.uint8))
        assert torch.equal(orig.scales, new.scales)
        assert all(t.data_ptr() != src.data_ptr() for t in saved)
    residuals = [v for v in saved if v.dtype == torch.uint8 and v.size(-1) == width//2]
    assert len(residuals) == 2
    assert sum(t.numel() for t in residuals) * 2 == sum(t.numel() for t in leaves[:2])
    got = _grads(tuple(t.dequantize(torch.float32) for t in refined), leaves, dy)
    for actual, ref in zip(got, expected, strict=True):
        assert torch.isfinite(actual).all()
        assert (actual.float()-ref.float()).norm() <= .012 * ref.float().norm() + 2e-5


def test_zero_and_singular():
    leaves = _inputs(64, torch.float32, "THD", "cpu")
    with torch.no_grad():
        leaves[0].zero_()
    q, _ = _run(leaves, "THD", output_format="mxfp8", backward_state="residual")
    q.dequantize().sum().backward()
    assert torch.isfinite(leaves[0].grad).all() and not leaves[2].grad.any()
    leaves = _inputs(64, torch.float32, "THD", "cpu", degenerate=True)
    q, _ = _run(leaves, "THD", output_format="mxfp8", backward_state="residual")
    with pytest.raises(RuntimeError, match="invertible"):
        q.dequantize().sum().backward()


def test_refined_opcheck(device):
    from rtx.qk_prologue import _refined_forward
    q, _, w, _, s, c = (v.detach() for v in _inputs(64, torch.bfloat16, "THD", device))
    torch.library.opcheck(_refined_forward, (q, w[0].expand(q.size(1), -1), s[:, 0], c[:, 0], 1e-5, "off"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("dynamic", (False, True))
def test_refined_fullgraph(dynamic):
    def f(*args):
        values = _run(args, "THD", output_format="mxfp8", backward_state="residual")
        return tuple(t.dequantize() for t in values)

    compiled = torch.compile(f, fullgraph=True, dynamic=dynamic)
    inputs = _inputs(64, torch.bfloat16, "THD", "cuda")
    for length in (5, 3 if dynamic else 5):
        leaves = tuple((x[:length] if i in (0, 1, 4, 5) else x).detach().requires_grad_()
                       for i, x in enumerate(inputs))
        eager = f(*leaves)
        result = compiled(*leaves)
        dy = _upstream(eager, torch.bfloat16)
        torch.testing.assert_close(result, eager, rtol=0, atol=0)
        torch.testing.assert_close(_grads(result, leaves, dy), _grads(eager, leaves, dy), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_refined_tuner_oracles():
    from rtx.autotune import qk_prologue as tuner
    from rtx.autotune.effort import AutotunePolicy
    from rtx.qk_prologue import _refined_forward

    q, _, w, log, s, c = (t.detach() for t in _inputs(64, torch.bfloat16, "THD", "cuda"))
    a, gain, s, c = w[0].expand(q.size(1), -1), log[:, 0, 0], s[:, 0], c[:, 0]
    policy = AutotunePolicy.preset("quick")
    validate = tuner._make_evaluator(q, a, s, c, 1e-5, True, policy, log_gain=gain, refined=True)
    for cfg in tuner._forward_candidates(*q.shape, True)[:3]:
        result = validate(cfg, validate_only=True)
        assert result.status == "ok", result
    payload, scales, inv, bits = _refined_forward(q, a, s, c, 1e-5, "off", gain)
    validate = tuner._make_backward_evaluator(q, None, a, s, c, inv, payload, scales, 15, q.dtype,
                                               policy, log_gain=gain, residual=bits)
    for cfg in tuner._backward_candidates(*q.shape)[:2]:
        result = validate(cfg, validate_only=True)
        assert result.status == "ok", result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("state,singular", [("output", "affine"), ("residual", "rope")])
def test_cuda_inverse_guard_without_debug(state, singular):
    # A device assertion invalidates its context. Keep that context isolated.
    import os
    import subprocess
    import sys

    check = """
import sys
import torch
import rtx

layer = rtx.RMSNormRoPEScale(2, 64, output_format="mxfp8", backward_state=sys.argv[1],
                            tuning_policy=False, device="cuda")
x = torch.randn(35, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
s = torch.zeros(35, 32, device="cuda")
c = torch.ones_like(s)
q, _ = layer(x, x, s, c)
q.dequantize().sum().backward()
torch.cuda.synchronize()
print("regular backward passed", flush=True)
if sys.argv[2] == "affine":
    with torch.no_grad():
        layer.rmsnorm_weight[0, 0, -1] = 0
else:
    c[-1, -1] = 0
q, _ = layer(x, x, s, c)
q.dequantize().sum().backward()
torch.cuda.synchronize()
"""
    proc = subprocess.run([sys.executable, "-c", check, state, singular], capture_output=True,
                          env=dict(os.environ, TRITON_DEBUG="0"), timeout=120)
    assert b"regular backward passed" in proc.stdout, proc.stderr[-2000:]
    assert proc.returncode != 0
    # CUDA can surface the error before it flushes the kernel's message.
    assert b"device-side assert" in proc.stderr, proc.stderr[-2000:]
