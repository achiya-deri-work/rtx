"""CuTe saved-state byte views, including misaligned contiguous slices."""

import pytest
import torch

from rtx._glu_saved import _packed_product_grad, _product, _product_grad, _unpack_bytes

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12, reason="requires SM12x"
)


def shifted(x):
    y = x.new_empty(x.numel() + 1)[1:].view_as(x)
    return y.copy_(x)


@pytest.mark.parametrize("width", [31, 32, 65, 128, 1536])
def test_saved_alignment(width):
    torch.manual_seed(1131)
    x = torch.randn(34, 2 * width, device="cuda", dtype=torch.bfloat16)
    x[:2].zero_()
    y, p, s = _product(x, "silu", True, True)
    raw = p.view(torch.uint8)
    assert torch.equal(y, _unpack_bytes(raw, s, width))
    assert torch.equal(y, _unpack_bytes(shifted(raw), s, width))
    assert not raw[:, width:].count_nonzero()
    dy = torch.randn(17, width, device="cuda", dtype=torch.bfloat16)
    ref = _product_grad(y.view(17, 2 * width), dy, "silu")
    for data, grad in [(raw, dy), (shifted(raw), dy), (raw, shifted(dy))]:
        assert torch.equal(_packed_product_grad(data, s, grad, "silu"), ref)


def test_packed_opcheck():
    x = torch.randn(18, 256, device="cuda", dtype=torch.bfloat16)
    y, p, s = _product(x, "relu", True, False)
    torch.library.opcheck(_packed_product_grad, (p.view(torch.uint8), s, y[:9], "silu"))


def test_reblock_alignment():
    from types import SimpleNamespace

    from rtx.kernels.mxfp8_saved_dw import reblock

    x = torch.randn(96, 256, device="cuda", dtype=torch.bfloat16)
    dy, p, s = _product(x, "silu", True, False)
    payload = p.view(torch.uint8)

    def run(grad, data):
        runner = SimpleNamespace(
            quantized_a=torch.empty((128, 96), dtype=torch.uint8, device="cuda"),
            quantized_b=torch.empty((128, 96), dtype=torch.uint8, device="cuda"),
            scales_a=torch.empty((128, 3), dtype=torch.uint8, device="cuda"),
            scales_b=torch.empty((128, 3), dtype=torch.uint8, device="cuda"),
        )
        reblock(grad, data, s, runner)
        return vars(runner)

    ref = run(dy, payload)
    torch.testing.assert_close(run(shifted(dy), payload), ref, rtol=0, atol=0)
    torch.testing.assert_close(run(dy, shifted(payload)), ref, rtol=0, atol=0)


@pytest.mark.parametrize("width", [128, 512, 1024, 1536])
def test_vector_silu_matches_unaligned(width):
    torch.manual_seed(191)
    gu = torch.randn(33, 2 * width, device="cuda", dtype=torch.bfloat16)
    gu[0].zero_()
    dy = torch.randn(33, width, device="cuda", dtype=torch.bfloat16)
    for pack, mx_forward in [(False, False), (True, False), (True, True)]:
        got = _product(gu, "silu", pack, mx_forward)
        ref = _product(shifted(gu), "silu", pack, mx_forward)
        for fast, scalar in zip(got, ref, strict=True):
            assert torch.equal(fast.view(torch.uint8), scalar.view(torch.uint8))
    assert torch.equal(_product_grad(gu, dy, "silu"), _product_grad(gu, shifted(dy), "silu"))
