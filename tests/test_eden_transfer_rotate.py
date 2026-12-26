"""Check the single-product rotation probe against both the oracle and stock packing."""

import pytest
import torch

from benchmarks.eden_qkv_source import decode
from benchmarks.eden_transfer_rotate import pack
from benchmarks.reference_ms_eden import fp4_rne
from rtx._frozen_eden import _fixed_operand

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def rotate(x, mask):
    signs = 1 - 2 * ((mask[:, None] >> torch.arange(16, device=x.device)) & 1)
    a = x.float() * signs.flatten()
    for i in range(7):
        b, c = a.reshape(-1, 2, 1 << i).unbind(1)
        a = torch.stack((b + c, b - c), 1)
    return a.reshape_as(x) * 128**-0.5


def oracle(x, outer, both):
    b = x.view(-1, 16)

    def candidate(level):
        s = (b.abs().amax(-1, keepdim=True) / (level * outer)).clamp(2**-6, 448).to(
            torch.float8_e4m3fn
        ).float() * outer
        v = fp4_rne(b * s.reciprocal()) * s
        return v, (v - b).square().sum(-1, keepdim=True)

    a, ea = candidate(6)
    c, ec = candidate(4)
    return (torch.where(ec < ea, c, a) if both else a).view_as(x)


@pytest.mark.parametrize("width", [768, 1024])
@pytest.mark.parametrize("weight", [False, True])
@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("both", [False, True])
def test_pack(width, weight, rotated, both):
    torch.manual_seed(331)
    mask = torch.randint(65536, (width // 16,), device="cuda", dtype=torch.int32)
    x = (torch.randn(256, width, device="cuda") * (0.02 if weight else 1)).bfloat16()
    x[0] = 0
    x[1] *= 2**-13
    x[2, ::16] *= 120
    outer = 2 ** (-10 if weight else -7)
    q, s = pack(x, mask, weight, rotated, both)
    if both and not rotated:
        a, b, _ = _fixed_operand(x, weight)
        assert q.equal(a) and s.view(torch.uint8).equal(b.view(torch.uint8))
    expected = oracle(rotate(x, mask) if rotated else x.float(), outer, both)
    assert decode(q, s, outer).float().equal(expected)
