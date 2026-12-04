import pytest
import torch

from rtx.formats import MXTensor
from rtx.formats.qk_mxfp8 import make_qk_mxfp8_tensor
from rtx.qk_prologue import qknorm_rope_scale


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_qk_mxfp8_aliases_packed_data_and_decodes_before_narrowing(dtype):
    payload = torch.full((2, 3, 1, 64), 256.0).to(torch.float8_e4m3fn)
    codes = torch.tensor([97, 127], dtype=torch.uint8).expand(2, 3, 1, 2).clone()
    value = make_qk_mxfp8_tensor(payload, codes, dtype)
    assert isinstance(value, MXTensor)
    assert value.shape == payload.shape and value.dtype == dtype
    assert value.block_size == 32
    assert value.qdata.data_ptr() == payload.data_ptr()
    assert value.scale.dtype is torch.float8_e8m0fnu
    assert value.scales.data_ptr() == codes.data_ptr()
    expected = torch.cat((torch.full((32,), 2.0**-22), torch.full((32,), 256.0)))
    torch.testing.assert_close(
        value.dequantize(), expected.to(dtype).expand(payload.shape), rtol=0, atol=0
    )


class _SyntheticProducer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source):
        payload = source.to(torch.float8_e4m3fn)
        scales = torch.full(
            (*source.shape[:-1], 1), 127, dtype=torch.uint8, device=source.device
        )
        return make_qk_mxfp8_tensor(payload, scales, source.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad


@pytest.mark.parametrize("compiled", [False, True])
def test_qk_mxfp8_dequantized_consumer_passes_wide_gradients(compiled):
    def consumer(source):
        return _SyntheticProducer.apply(source).dequantize(torch.float32)

    src = torch.ones((3, 2, 32), dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.linspace(-0.2, 0.2, src.numel()).reshape(2, 3, 32).transpose(0, 1)
    if compiled:
        consumer = torch.compile(consumer, fullgraph=True, backend="aot_eager")
    decoded = consumer(src)
    (actual,) = torch.autograd.grad(decoded, (src,), upstream)
    torch.testing.assert_close(actual, upstream.bfloat16(), rtol=0, atol=0)


def test_compiled_qk_mxfp8_consumer_accepts_changing_token_shapes():
    def consumer(q, k, weight, log_scale, sin, cos):
        query, key = qknorm_rope_scale(
            q, k, weight, log_scale, sin, cos,
            output_format="mxfp8", tuning_policy=False,
        )
        query_loss = query.dequantize().float().square().mean()
        key_loss = key.dequantize().float().abs().mean()
        return query_loss + key_loss

    compiled = torch.compile(consumer, backend="aot_eager", fullgraph=True)
    generator = torch.Generator().manual_seed(191)
    weight = torch.ones(2, 1, 64, requires_grad=True)
    log_scale = torch.zeros(2, 1, 1, requires_grad=True)
    for shape in ((7, 2, 64), (2, 2, 7, 64), (2, 2, 11, 64)):
        q = torch.randn(shape, generator=generator, dtype=torch.bfloat16).requires_grad_()
        k = torch.randn(shape, generator=generator, dtype=torch.bfloat16).requires_grad_()
        length = shape[-2] if len(shape) == 4 else shape[0]
        angle = torch.randn(length, 32, generator=generator)
        args = (q, k, weight, log_scale,
                angle.sin().requires_grad_(), angle.cos().requires_grad_())
        expected = consumer(*args)
        actual = compiled(*args)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, args), torch.autograd.grad(expected, args)
        )
