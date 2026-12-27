"""Exercise the public Torch dispatchers, including routing and restoration."""

from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch
from torch.nn import attention as registry
from torch.nn.attention.varlen import AuxRequest, varlen_attn, varlen_attn_out
from torch.nn.functional import scaled_dot_product_attention as sdpa

from rtx import attention, flash_attention
from rtx.torch_attention import register_flash_attention_impls


gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                         reason="SM120 required")


@contextmanager
def provider(name):
    register_flash_attention_impls()
    prev = registry.current_flash_attention_impl()
    registry.activate_flash_attention_impl(name)
    try:
        with registry.sdpa_kernel(registry.SDPBackend.FLASH_ATTENTION):
            yield
    finally:
        if prev is None:
            registry.restore_flash_attention_impl()
        else:
            registry.activate_flash_attention_impl(prev)


def test_registration():
    prev = registry.current_flash_attention_impl()
    register_flash_attention_impls()
    register_flash_attention_impls()
    assert {"RTX", "RTX_MXFP8", "RTX_MXFP8_CUTE"} <= set(registry.list_flash_attention_impls())
    assert registry.current_flash_attention_impl() == prev
    with provider("RTX"):
        with provider("RTX_MXFP8"):
            assert registry.current_flash_attention_impl() == "RTX_MXFP8"
        assert registry.current_flash_attention_impl() == "RTX"
    assert registry.current_flash_attention_impl() == prev


def inputs(packed, d):
    torch.manual_seed(521)
    shapes = [(258, h, d) if packed else (2, h, 129, d) for h in (4, 2, 2)]
    return tuple(torch.randn(shape, dtype=torch.bfloat16, device="cuda") for shape in shapes)


def offsets():
    return torch.tensor([0, 97, 258], device="cuda", dtype=torch.int32)


def direct(xs, packed, causal, mx):
    cu = offsets() if packed else None
    args = xs if packed else [x.transpose(1, 2) for x in xs]
    out = flash_attention(*args, cu_seqlens_q=cu, cu_seqlens_k=cu, causal=causal, scale=.125,
                          inference_precision="mxfp8" if mx else None)
    return out if packed else out.transpose(1, 2)


@gpu
@pytest.mark.parametrize("name", ["RTX", "RTX_MXFP8", "RTX_MXFP8_CUTE"])
@pytest.mark.parametrize("packed", [False, True])
def test_bf16_training(name, packed):
    xs = tuple(x.requires_grad_() for x in inputs(packed, 64))
    cu = offsets()
    expected = direct(xs, packed, True, False)
    do = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, xs, do)
    with provider(name), patch.object(attention, "_flash_backward", wraps=attention._flash_backward) as bwd:
        if packed:
            out = varlen_attn(*xs, cu, cu, 161, 161, window_size=(-1, 0), enable_gqa=True, scale=.125)
        else:
            out = sdpa(*xs, is_causal=True, enable_gqa=True, scale=.125)
        assert out.stride() == xs[0].stride()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        grads = torch.autograd.grad(out, xs, do)
        bwd.assert_called_once()
        for g, ref in zip(grads, reference):
            torch.testing.assert_close(g, ref, atol=.004, rtol=.01)


@gpu
@torch.inference_mode()
@pytest.mark.parametrize("packed", [False, True])
def test_cute_provider_d64(packed):
    from rtx.kernels import mx_attention_cute as kernels

    # Custom D64 scale takes Triton under the automatic policy. Exercise the
    # override on a fused projection view with different per-token scales.
    torch.manual_seed(932)
    shape = (258, 8, 64) if packed else (2, 129, 8, 64)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    x[..., ::2, :, :32] *= 8
    x[..., 1::2, :, 32:] *= .125
    xs = x.split((4, 2, 2), -2)
    if not packed:
        xs = tuple(t.transpose(1, 2) for t in xs)
    cu = offsets()

    def run():
        if packed:
            return varlen_attn(*xs, cu, cu, 161, 161, enable_gqa=True, scale=.1)
        return sdpa(*xs, enable_gqa=True, scale=.1)

    with patch.object(kernels, "launch", wraps=kernels.launch) as launches:
        with provider("RTX_MXFP8"):
            reference = run()
        launches.assert_not_called()
        with provider("RTX_MXFP8_CUTE"):
            out = run()
        ops = [call.args[0] for call in launches.call_args_list]
        assert len(ops) == 2 and isinstance(ops[0], kernels.Pack) and ops[0].inference
        assert isinstance(ops[-1], kernels.Forward) and ops[-1].write_lse
    assert (out.float() - reference.float()).norm() < .005 * reference.float().norm()


@gpu
@torch.no_grad()
def test_cute_provider_requires_inference_mode():
    from rtx import _attention_inference

    xs = inputs(False, 64)
    with provider("RTX_MXFP8_CUTE"), patch.object(_attention_inference, "_launch") as launch:
        sdpa(*xs, enable_gqa=True)
        with torch.inference_mode():
            sdpa(xs[0][:, :, :1], *xs[1:], enable_gqa=True)
        launch.assert_not_called()


@gpu
@torch.inference_mode()
@pytest.mark.parametrize("packed", [False, True])
def test_mx_output_and_lse(packed):
    xs = inputs(packed, 128)
    cu = offsets()
    expected = direct(xs, packed, False, True)
    with provider("RTX_MXFP8"):
        if packed:
            opts = dict(return_aux=AuxRequest(lse=True), enable_gqa=True, scale=.125)
            out, lse = varlen_attn(*xs, cu, cu, 161, 161, **opts)
            dest = torch.empty_like(out)
            actual, stats = varlen_attn_out(dest, *xs, cu, cu, 161, 161, **opts)
            assert actual is dest
            torch.testing.assert_close(dest, out)
            torch.testing.assert_close(stats, lse)
        else:
            out, lse = torch.ops.aten._scaled_dot_product_flash_attention(*xs, scale=.125)[:2]
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        # Reference the actual quantized Q/K logits, including packed sequence boundaries.
        def quant(x):
            blocks = x.float().unflatten(-1, (-1, 32))
            scales = (blocks.abs().amax(-1, keepdim=True) / 448).log2().ceil().exp2()
            return ((blocks / scales).to(torch.float8_e4m3fn).float() * scales).flatten(-2)

        q, k = map(quant, xs[:2])

        def ref(a, b):
            return ((a @ b.repeat_interleave(2, -3).transpose(-1, -2)) * .125).logsumexp(-1)

        if packed:
            target = torch.cat([ref(a.transpose(0, 1), b.transpose(0, 1))
                                for a, b in zip(q.split([97, 161]), k.split([97, 161]))], -1)
        else:
            target = ref(q, k)
        torch.testing.assert_close(lse, target, atol=2e-5, rtol=1e-5)


@gpu
def test_fallback_and_restore():
    xs = inputs(False, 64)
    half = tuple(x.half().requires_grad_() for x in xs)
    cu = offsets()
    packed = inputs(True, 64)

    def native():
        out = sdpa(*half, enable_gqa=True, scale=.15)
        grad = torch.autograd.grad(out.sum(), half)
        local = varlen_attn(*packed, cu, cu, 161, 161, window_size=(16, 2), enable_gqa=True)
        return out, *grad, local

    with registry.sdpa_kernel(registry.SDPBackend.FLASH_ATTENTION):
        expected = native()
        with patch.object(attention, "_flash_forward", side_effect=AssertionError("unexpected RTX call")):
            with provider("RTX"):
                torch.testing.assert_close(native(), expected)
                drop = sdpa(*xs, enable_gqa=True, dropout_p=.15)
                assert torch.isfinite(drop).all()
            sdpa(*xs, enable_gqa=True)


@gpu
@torch.inference_mode()
@pytest.mark.parametrize("name", ["RTX_MXFP8", "RTX_MXFP8_CUTE"])
def test_compiled_sdpa(name):
    xs = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in inputs(False, 64)]
    expected = direct(xs, False, True, True)
    with provider(name):
        def model(q, k, v):
            return sdpa(q, k, v, is_causal=True, scale=.125, enable_gqa=True)

        result = torch.compile(model, fullgraph=True)(*xs)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


@gpu
def test_compiled_bf16_training():
    xs = tuple(x.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
               for x in torch.randn(3, 2, 4, 257, 64, device="cuda", dtype=torch.bfloat16))

    def model(q, k, v):
        return sdpa(q, k, v)

    with provider("RTX"):
        expected = model(*xs)
        do = torch.randn_like(expected)
        ref = torch.autograd.grad(expected, xs, do)
        with patch.object(attention, "_flash_backward", wraps=attention._flash_backward) as bwd:
            out = torch.compile(model, fullgraph=True)(*xs)
            grads = torch.autograd.grad(out, xs, do)
            bwd.assert_called_once()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(grads, ref, rtol=.01, atol=.004)
