"""The saved layout is the exact expert-local transpose of the forward X."""

import pytest
import torch

from benchmarks.compare_nvfp4_packed_gemm import decode, row_major_scales
from benchmarks.situ_square_input import pack
from rtx._nvfp4_mlp_reference import _fp4
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_square_weights import SquareWeights

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize("single", [False, True])
def test_square_activation(single):
    torch.manual_seed(871)
    e, c, k, d = 8, 256, 4, 512
    n = e * c // k
    x = torch.randn(n, d, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(e, 256, d, dtype=x.dtype, device=x.device)
    w = torch.randn(e, d, 128, dtype=x.dtype, device=x.device)
    ids = torch.stack([torch.randperm(n, device="cuda") for _ in range(k)])
    inv = (ids.argsort(1) + n * torch.arange(k, device="cuda")[:, None]).T.contiguous()
    ids = ids.view(e, c)
    x[:, 16:32] = 0
    x[::8] += 4
    outs = pack(x, g, w, ids, inv, 0, 0, True, True, True, single)
    q, s, r, index, qt, st = outs[10:]
    assert torch.equal(index, ids.int().flatten())
    assert torch.all(r == 1) and torch.all(outs[0] == 1)
    scales = row_major_scales(s, e * c, d, "mma128")
    original = decode(q, scales, outs[1][0])
    saved = decode(qt, row_major_scales(st, e * d, c, "mma128"), outs[1][0])
    assert torch.equal(original.view(e, c, d).mT, saved.view(e, d, c))
    source = x[ids.flatten()]
    if single:
        a = source.float().view(e * c // 16, 16, d // 16, 16)
        peak = a.abs().amax((1, 3), keepdim=True)
        scale = (peak * (128 / 6)).clamp(2**-6, 448).to(
            torch.float8_e4m3fn
        ).float() / 128
        expected = _fp4(a * scale.reciprocal()) * scale
        assert torch.equal(original, expected.view_as(original))
    else:
        targets = (q, s, qt, st)
        ref = [torch.empty_like(t) for t in targets]
        launch(SquareWeights(c, d, False, True), e * c, d, source, outs[1][:1], *ref)
        for a, b in zip(targets, ref, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
