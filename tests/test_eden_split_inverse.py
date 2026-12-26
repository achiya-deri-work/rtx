"""Exercise both sides of the MS-EDEN reciprocal guard on real GPU packs."""

import pytest
import torch

from benchmarks.compare_eden_inverse import FastAdjoint, FastGradient
from rtx.kernels.eden_dual_gradient import GuardedDualGradient
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_adjoint import CorrectedDerivative

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)


@pytest.mark.parametrize("kind", ["projection", "down", "gate_up"])
def test_inverse_bytes(kind):
    m, k = 256, 384
    gate = kind == "gate_up"
    gen = torch.Generator(device="cuda").manual_seed(881)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float32, generator=gen)

    x = rand(m, k)
    pre = rand(m, 2 * k).bfloat16()
    sx, sw = rand(128), rand(128)
    eq = torch.ones(m, device="cuda")
    count = m * k * (2 if gate else 1)

    def run(fast):
        outputs = [
            torch.empty(count // div, dtype=dtype, device="cuda")
            for _ in range(2)
            for div, dtype in ((2, torch.uint8), (16, torch.bfloat16))
        ]
        if gate:
            cls = FastAdjoint if fast else CorrectedDerivative
            op = cls(
                "paired",
                32,
                threads=256,
                vpl=16,
                capacity=m,
                refine=True,
                rotation_size=16,
                wide_loads=True,
                stream_reads=True,
            )
            launch(op, m, k, x, eq, pre, sx, sw, *outputs)
        else:
            cls = FastGradient if fast else GuardedDualGradient
            op = cls(True, kind == "down")
            outputs.extend([x.new_empty(m * k // 2048), x.new_empty(2)])
            launch(op, m, k, x.bfloat16(), sx, sw, *outputs)
        return outputs

    for scale in (1.0, 2.0**-85, 2.0**-63, 2.0**35):
        x.copy_(rand(m, k) * scale)
        x[::4] = -0.0
        x[1::4, ::3] = 0.0
        x[2::4, ::16] = 2.0**-90
        x[3::4, ::16] = -(2.0**-130)
        for a, b in zip(run(False), run(True), strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
