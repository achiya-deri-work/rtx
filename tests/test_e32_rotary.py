import pytest
import torch

from benchmarks import e32_rotary as study
from benchmarks import tail_fast_rope as rope


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("fit_qk", [False, True])
def test_e32_rotary_operands(zero, fit_qk):
    from rtx import _eden_dx_fit as fit

    gen = torch.Generator(device="cuda").manual_seed(741)

    def sample(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    y = sample(16, 512, 1536)
    norm = sample(2, 64)
    phase = torch.randn(512, 32, device="cuda", generator=gen)
    q, k, v = sample(3, 16, 512, 8, 64).unbind()
    for g in (q, k, v):
        g[:, : 512 if zero else 32].zero_()
    x, w = sample(8192, 512), sample(1536, 512)
    seeds = torch.tensor([3, -209855574876429, 19], device="cuda", dtype=torch.int64)
    inputs = [y, norm, phase.cos(), phase.sin(), q, k, v]
    grad, part = rope.backward(*inputs, 8)
    expected = (
        fit._axes(grad.flatten(0, 1), seeds, [x, w], True, 1)
        if fit_qk
        else study.rounding._axes(grad.flatten(0, 1), seeds, 1, [x, w])
    )
    for tiles in (1, 2, 4):
        actual = study.packed([*inputs, x, w], seeds, 1, tiles, fit_qk)
        for i, (a, b) in enumerate(zip(actual, [*expected, part], strict=True)):
            assert (a.shape, a.dtype, a.stride()) == (b.shape, b.dtype, b.stride())
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (tiles, i)
