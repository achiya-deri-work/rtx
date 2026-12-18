"""Independent small oracles for the activation storage study."""
import pytest
import torch
from torch.nn import functional as F

from benchmarks._activation_storage import Down, gated, pack, unpack
from benchmarks.check_activation_state import _DenseDerivative


def test_e8m0_boundaries():
    peaks = torch.tensor([0., .125, 1.75, 1.75001, 3.5, 448., 449.])
    x = torch.zeros(7, 32)
    x[:, 0], x[:, 1] = peaks, -peaks
    payload, codes = pack(x)
    assert codes.flatten().tolist() == [1, 116, 119, 120, 120, 127, 128]
    assert payload.element_size() == codes.element_size() == 1
    assert payload.numel() + codes.numel() == x.numel() // 32 * 33
    assert torch.isfinite(unpack(payload, codes)).all()


@pytest.mark.parametrize("activation", ["silu", "situ"])
@pytest.mark.parametrize("mode", ["bf16", "both", "saved"])
def test_storage_gradient(activation, mode):
    torch.manual_seed(14)
    gate, up = (torch.randn(71, 96, requires_grad=True) for _ in range(2))
    w = torch.randn(64, 96, dtype=torch.bfloat16, requires_grad=True)
    h = gated(gate, up, activation)
    out = Down.apply(h, w, mode)
    args = out.grad_fn.saved_tensors
    if mode != "bf16":
        assert args[1].dtype == torch.float8_e4m3fn and args[2].dtype == torch.uint8
        assert args[2].shape == (71, 3)
    dy = torch.randn(64, 71, dtype=torch.bfloat16).T
    grads = torch.autograd.grad(out, (gate, up, w), dy, retain_graph=True)
    # Explicit exponent-bit rule, independent of the study's log2/ceil quantizer.
    z = h.detach().reshape(71, 3, 32)
    mantissa, exponent = torch.frexp(z.abs().amax(-1, keepdim=True))
    scale = torch.exp2((exponent - 9 + (mantissa > .875)).float())
    decoded = ((z / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(h).bfloat16()
    dense = h.bfloat16()
    expected = F.linear(decoded if mode == "both" else dense, w)
    gx = torch.autograd.grad(dense, (gate, up), dy @ w)
    gw = dy.T @ (dense if mode == "bf16" else decoded)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(grads, (*gx, gw), atol=0, rtol=0)


def test_control_retains_dense_derivative():
    x = torch.arange(8., requires_grad=True)
    quantized = (x.detach() + 1).square()
    out = _DenseDerivative.apply(x.square(), quantized)
    torch.testing.assert_close(out, quantized)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), x)[0], 2 * x)
