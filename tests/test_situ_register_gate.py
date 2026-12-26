"""1x16 warp-local FP32 exchange retains both the saved and packed outputs."""

from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu
from test_situ_experts import case

from rtx.autotune.situ_experts import _space
from rtx.experimental_situ_eden import SiTUSchedule, _product
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts


def test_register_space():
    with pytest.raises(ValueError, match="schedule"):
        SiTUSchedule(
            gate_warps=8, gate_stripe=True, gate_staged=True, gate_path="register"
        )
    for capacity in (512, 1024):
        axes, plans = _space(
            capacity,
            128,
            "hidden",
            rotation_size=16,
            square_weights=True,
            scatter_eligible=True,
            down_panels=(0, 384),
        )
        assert "register" in axes["gate"]
        reg = next(p for p in plans if p.gate == "register")
        assert reg.scatter_dy and replace(reg, gate="tma") in plans
        assert plans.index(reg) < 8 if capacity <= 512 else plans.index(reg) >= 8


@gpu
@pytest.mark.parametrize("e,d,h", [(1, 384, 128), (3, 512, 256), (4, 768, 128)])
@pytest.mark.parametrize("save", [False, True])
def test_payload(e, d, h, save):
    torch.manual_seed(501)
    n = e * 256

    def packed(m):
        return torch.randint(256, (m, d // 2), device="cuda", dtype=torch.uint8)

    def scale(m):
        return torch.rand(m, d // 16, device="cuda").to(torch.float8_e4m3fn)

    args = (
        packed(n),
        packed(e * 2 * h),
        scale(n),
        scale(e * 2 * h),
        torch.tensor([0.5, 0.01], device="cuda"),
        [torch.rand(n, device="cuda")],
    )
    args[-1][0][::3] = 0
    ref = _product(*args, "gate_tma_row", 16, experts=e, save_pre=save)
    got = _product(*args, "gate_register_row", 16, experts=e, save_pre=save)
    for a, b in zip(ref[int(not save) :], got[int(not save) :], strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
@pytest.mark.parametrize("compiled", [True, False])
def test_backward(compiled):
    args, ids, inv, dy = case(131, 384)

    def fn(x, gu, w, v, gate):
        return situ_eden_routed_experts(
            x,
            gu,
            w,
            (ids, v, inv),
            schedule=SiTUExpertSchedule(gate=gate),
            rotation_size=16,
            square_weights=True,
            route_gradient="hidden",
        )

    if compiled:
        fn = torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

    def replay(gate):
        torch.manual_seed(182)
        y = fn(*args, gate)
        grads = torch.autograd.grad(y, args, dy)
        return y, grads, torch.cuda.get_rng_state()

    torch.testing.assert_close(replay("register"), replay("tma"), rtol=0, atol=0)
