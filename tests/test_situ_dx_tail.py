"""Check the independent dW and ordered dX tasks in the E32 schedule study."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.probe_situ_dx_tail import variants
from benchmarks.situ_axis_pairs import weight_args, weight_op
from benchmarks.situ_dx_tail import TAILS
from benchmarks.situ_dx_warps import compile_warps


def test_tail_candidates():
    names = [v for scheme in (False, True, "batch") for v in variants(scheme)]
    assert len(names) == len(set(names)) == 112
    assert set(TAILS.values()) <= set(names)


@gpu
@pytest.mark.parametrize("capacity,layout", [(512, "base"), (1024, "b42")])
def test_spare_warps(capacity, layout):
    torch.manual_seed(127)
    tokens = 8 * capacity

    def operands(m):
        return (
            torch.randint(256, (m, capacity // 2), device="cuda", dtype=torch.uint8),
            torch.ones((m, capacity // 16), device="cuda").to(torch.float8_e4m3fn),
        )

    a, sa = operands(8192)
    b, sb = operands(16384)
    w = (a, b, sa, sb, torch.tensor([0.75, 0.25], device="cuda"))
    out = torch.empty((8192, 512), dtype=torch.bfloat16, device="cuda")
    expected = torch.empty_like(out)
    weight_op(w, expected)()
    args = weight_args(w, out)
    fn = compile_warps(capacity, -16, 170, layout)
    dx = torch.empty((tokens, 512), device="cuda", dtype=torch.bfloat16)
    source = torch.randn((4 * tokens, 512), device="cuda", dtype=torch.bfloat16)
    for _ in range(2):
        inv = torch.randperm(4 * tokens, device="cuda").reshape(tokens, 4)
        inv[0::17, 0] = -1
        inv[1::17, 2] = 4 * tokens
        inv[-1, :] = -1
        out.fill_(float("nan"))
        dx.fill_(float("nan"))
        fn(*args[:-1], (args[-1], (source.flatten(), inv.flatten(), dx.flatten())))
        ref = torch.zeros_like(dx, dtype=torch.float32)
        for ids in inv.unbind(1):
            valid = (ids >= 0) & (ids < len(source))
            ref += torch.where(
                valid[:, None], source[ids.clamp(0, len(source) - 1)], 0
            ).float()
        assert torch.equal(dx, ref.bfloat16())
        assert torch.equal(out, expected)
