"""Packed square Q/K producer, its layout, scale boundaries and backward."""
import pytest
import torch

import rtx
from rtx._qk_mxfp8_square import square_prologue

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires SM120",
)


@requires_sm120
@pytest.mark.parametrize("d", (32, 64, 128))
def test_square_prologue(d):
    torch.manual_seed(731)
    lengths = (31, 0, 64, 7)
    t = sum(lengths)
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    layer = rtx.RMSNormRoPEScale(8, d, initial_scale=1., output_format="mxfp8", tuning_policy=False, device="cuda")
    q, k = (torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True) for h in (8, 2))
    angle = torch.randn(t, d//2, device="cuda")
    sin, cos = angle.sin(), angle.cos()
    with torch.no_grad():
        layer.scales[:, 0, 0].copy_(torch.linspace(-.5, .5, 8, device="cuda"))
        layer.rmsnorm_weight.uniform_(.5, 1.5)
    qm, km = square_prologue(layer, q, k, sin, cos, cu, max(lengths))
    for i, (x, mx) in enumerate(((q, qm), (k, km))):
        xf = x.float()
        w = layer.rmsnorm_weight[i] * (layer.scales[:, 0].exp() if i == 0 else 1.)
        lo, hi = ((xf * torch.rsqrt(xf.square().mean(-1, keepdim=True)+layer.eps)) * w).chunk(2, -1)
        y = torch.cat((lo*cos[:,None] - hi*sin[:,None], lo*sin[:,None] + hi*cos[:,None]), -1)
        for segment, payload, codes in zip(y.split(lengths), mx.payload.split(lengths), mx.scales.split(lengths), strict=True):
            for src, val, code in zip(segment.split(32),payload.split(32),codes.split(32),strict=True):
                if not src.numel():
                    continue
                z = src.unflatten(-1, (-1,32))
                exp = (z.abs().amax((0,3))/448.).log2().ceil()
                assert torch.equal((exp+127).to(torch.uint8).expand_as(code),code)
                ref = (z * (-exp).exp2()[None,:,:,None]).to(torch.float8_e4m3fn).flatten(-2)
                # FP32 FMA may break an occasional tie in the independently evaluated RoPE.
                assert (ref.view(torch.uint8) != val.view(torch.uint8)).float().mean() < .001
    args = (q,k,*layer.parameters())
    dy = tuple(torch.randn_like(x) for x in (q,k))
    actual = torch.autograd.grad((qm,km),args,dy)
    fq,fk = layer(q,k,sin,cos)
    ref = torch.autograd.grad((fq,fk),args,dy)
    for a,b in zip(actual,ref,strict=True):
        assert (a.float()-b.float()).norm() <= .12*b.float().norm()+1e-5
