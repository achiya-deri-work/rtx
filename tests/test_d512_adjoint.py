"""Exercise panel slicing across native scale tiles and packed transpose buffers."""

import pytest
import torch

from benchmarks import d512_adjoint as layer


@pytest.mark.parametrize("m,rows", [(8192, 4096), (16384, 4096), (32768, 8192)])
def test_panels(m, rows):
    for divisor in (2, 16):
        # Test base offsets without allocating the two 2560-column operands.
        flat = torch.arange(m // divisor * 3)
        parts = []
        for i in layer.offsets(m, rows):
            view = flat[i // divisor :]
            parts.append(view.as_strided((3, rows // divisor), (m // divisor, 1)))
        assert torch.equal(torch.cat(parts, dim=1), flat.view(3, -1))


@pytest.mark.parametrize(
    "m,rows", [(4096, 2048), (8192, 16384), (8192, 0), (16384, 3072)]
)
def test_invalid(m, rows):
    with pytest.raises(ValueError):
        layer.offsets(m, rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires SM120")
@pytest.mark.parametrize("corrected", [False, True])
def test_operands(corrected):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    torch.manual_seed(844)
    m, n, k = 8192, 1280, 512

    def rand(*shape):
        return torch.rand(shape, device="cuda")

    def packed(r):
        return torch.randint(256, (r, k // 2), device="cuda", dtype=torch.uint8)

    def scale(r):
        return rand(r, k // 16).to(torch.float8_e4m3fn)

    args = [
        packed(m),
        packed(n),
        scale(m),
        scale(n),
        rand(2) * 0.001,
        [
            rand(m),
            torch.randn((m, 2 * n), device="cuda", dtype=torch.bfloat16),
            rand(128),
            rand(128),
        ],
    ]
    for stress in (False, True):
        if stress:
            args[0][::7].zero_()
            args[-1][1][::11].zero_()
        ref = layer.nv._product(*args, "adjoint_paired_wide", 16, False, 1, 16)
        alt = layer.panel(*args, 4096, corrected, False)
        for a, b in zip(ref, alt, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
