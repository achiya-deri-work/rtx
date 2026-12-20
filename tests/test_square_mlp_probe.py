"""Test numerical emulation independently of any SM120 packer."""

import pytest
import torch

from benchmarks.square_mlp import roundtrip, square_ste


@pytest.mark.parametrize("width", [32, 768, 1536])
def test_shared_scaling(width):
    gen = torch.Generator().manual_seed(82)
    x = torch.randn(96, width, generator=gen).bfloat16()
    x[:32, :32] = 0
    x[32:64, :32].clamp_(-1, 1)
    x[32, 0] = 1.75
    x[64, 0] = 448 + 2
    tiles = x.float().reshape(3, 32, -1, 32)
    peak = tiles.abs().amax(dim=(1, 3), keepdim=True)
    scale = (peak.double() / 448).log2().ceil().clamp_min(-126).exp2().float()
    expected = ((tiles / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(x)
    square = roundtrip(x, "square")
    assert torch.equal(expected, square.float())
    for mode in ("row", "column", "square"):
        assert torch.equal(roundtrip(square, mode), square)
    x.requires_grad_()
    dy = torch.randn(x.shape, generator=gen).bfloat16()
    y = square_ste(x)
    assert torch.equal(y, square)
    assert torch.equal(torch.autograd.grad(y, x, dy)[0], dy)


def test_neighbor_outlier():
    x = torch.ones(64, 64, dtype=torch.bfloat16)
    x[0, 0] = 2**-13
    x[31, 31] = 64
    assert roundtrip(x, "square")[0, 0] == 0
    for mode in ("row", "column"):
        assert roundtrip(x, mode)[0, 0] == x[0, 0]
    with pytest.raises(ValueError):
        roundtrip(x[:31], "square")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12, reason="requires SM12x CUDA"
)
@pytest.mark.parametrize("rows", [8192, 16384])
def test_actual_shared_payload(rows):
    """Verify the decoded surrogate against directly supplied shared bytes in both orientations."""
    from rtx._mlp_forward import forward
    from rtx._mlp_schedules import training_default
    from rtx._rms_mlp import _key
    from rtx.kernels.mxfp8 import MXFP8Problem
    from rtx.kernels.mxfp8_gemm import compile_mxfp8_gemm
    from rtx.kernels.mxfp8_quant import compile_mxfp8_quant

    width, hidden = 1536, 3072
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(72)

    def sample(m, n):
        return torch.randn(m, n, device=device, generator=gen, dtype=torch.bfloat16)

    z = sample(rows, width)
    z[::32, ::64] = 24  # force different per-axis exponents
    z[1::32, 1::64] = 2**-14
    gu = sample(2 * hidden, width) / 32
    down = sample(width, hidden) / 32
    blocks = z.float().reshape(rows // 32, 32, width // 32, 32)
    peak = blocks.abs().amax((1, 3))
    exp = (peak.double() / 448).log2().ceil().float()
    codes = (exp + 127).byte()
    payload = (blocks / exp[:, None, :, None].exp2()).to(torch.float8_e4m3fn).reshape_as(z)
    decoded = roundtrip(z, "square")
    key = _key(rows, width, hidden, width, None)
    packed = payload.view(torch.uint8), codes.repeat_interleave(32, dim=0)
    with torch.no_grad():
        direct = forward(z, gu, down, "silu", key, packed=packed, return_hidden=True)
        proxy = forward(decoded, gu, down, "silu", key, return_hidden=True)
    for a, b in zip(direct, proxy, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    # Test the gate/up dW GEMM on a fixed left operand. Reuse the same
    # payload transposed, with 32 identical scale codes per feature tile.
    dw = training_default(rows, width, hidden, width).gate_backward.dw

    def pack(t):
        m, k = t.shape
        q = torch.empty_like(t, dtype=torch.float8_e4m3fn)
        s = torch.empty(m, k // 32, device=device, dtype=torch.uint8)
        compile_mxfp8_quant(m, k, dw.quant_a, _byte_scales=True)(t, q, s)
        return q, s

    qa, sa = pack(sample(2 * hidden, rows))
    gemm = compile_mxfp8_gemm(MXFP8Problem(2 * hidden, width, rows), dw.gemm, _byte_scales=True)
    direct_dw, proxy_dw = torch.empty_like(gu), torch.empty_like(gu)
    gemm(qa, payload.T.contiguous(), sa, codes.T.contiguous().repeat_interleave(32, dim=0), direct_dw)
    qb, sb = pack(decoded.T.contiguous())
    gemm(qa, qb, sa, sb, proxy_dw)
    assert torch.isfinite(direct_dw).all() and torch.equal(direct_dw, proxy_dw)
