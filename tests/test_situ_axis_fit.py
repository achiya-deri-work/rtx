"""Independent references for shared E32 scale selection and scale rounding."""

import pytest
import torch
from cutlass import Int32, cute

from benchmarks.eden_qkv_source import decode
from benchmarks.situ_axis_fit import Nearest, policy
from benchmarks.situ_down_save import third_input
from rtx._nvfp4_mlp_reference import _fp4
from rtx.kernels.mxfp8_saved import launch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


class Convert:
    def __init__(self, src):
        self.op = Nearest(src, 0)

    @cute.jit
    def __call__(self, x, args, rows: Int32, width: Int32, stream):
        self.kernel(x, args[0], args[1]).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, scale, out):
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        out[i] = self.op.round_word(x, scale[0], scale, i * 4)


@pytest.mark.parametrize("outer", [1.0, 2**-20])
def test_nearest(outer):
    # Include every nonnegative finite E4M3 code, ties and saturation.
    codes = (
        torch.arange(127, dtype=torch.uint8, device="cuda")
        .view(torch.float8_e4m3fn)
        .float()
    )
    ties = (codes[:-1] + codes[1:]) / 2
    src = torch.cat(
        (codes, ties, torch.tensor([449, 500, 1024], device="cuda"))
    ).repeat(4)
    x = (src * outer).bfloat16().view(128, 8)
    out = x.new_empty((256,), dtype=torch.int32)
    launch(Convert(x), 2, 512, x, x.new_full((1,), outer, dtype=torch.float32), out)
    expected = (x.float() / outer).clamp(max=448).to(torch.float8_e4m3fn)
    assert torch.equal(out.view(torch.uint8), expected.flatten().view(torch.uint8))


def tiles(m):
    return (
        m.reshape(m.size(0), -1, 16, m.size(2) // 16, 16)
        .transpose(2, 3)
        .reshape(-1, 256)
        .float()
    )


@pytest.mark.parametrize(
    ("mode", "divisors"),
    [("fit", (4.375, 6.75)), ("tail", (6.0, 6.75)), ("three", (4.375, 6.75, 6.0))],
)
def test_weight_grids(mode, divisors):
    torch.manual_seed(900)
    x, g, w = [
        torch.randn(shape, device="cuda").mul_(scale).bfloat16()
        for shape, scale in (
            ((1024, 512), 1.0),
            ((32, 256, 512), 0.02),
            ((32, 512, 128), 0.006),
        )
    ]
    for t in (g, w):
        t[0] = 0
        t[1] *= 2**-16
        t[2, :, 0] = 1.25
    inv = torch.arange(4096, device="cuda").reshape(1024, 4)
    with policy(mode + "_rn"):
        saved = third_input(x, g, w, inv)
    for j, bank in ((2, g), (6, w)):
        a, b, c, d = saved[j : j + 4]
        f = decode(a, b, 1 / 1024).view_as(bank)
        if j == 2:
            f = f.view(32, 128, 2, 512).transpose(1, 2).reshape_as(bank)
        back = decode(c, d, 1 / 1024).view_as(bank.mT)
        assert torch.equal(f.mT, back)
        v = tiles(bank)
        peak = v.abs().amax(-1, keepdim=True)

        def ref(div, peak=peak, v=v):
            scale = (peak * (1024 / div)).clamp(2**-6, 448).to(
                torch.float8_e4m3fn
            ).float() / 1024
            return (_fp4(v / scale) * scale - v).square().sum(1)

        best = torch.stack([ref(d) for d in divisors]).amin(0)
        actual = (tiles(f) - v).square().sum(1)
        torch.testing.assert_close(actual, best, atol=1e-8, rtol=2e-5)
