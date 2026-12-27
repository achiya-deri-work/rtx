"""Staging the 1B benchmark must keep both histories independent during graph replay."""

import pytest
import torch

import rtx
from benchmarks.packed_recovery import _alternate_moments, _move_moments


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize("optimizer", [rtx.optim.AdamW, rtx.optim.Muon])
@pytest.mark.parametrize("share_masters", [False, True])
def test_alternating_history(optimizer, share_masters):
    def build(seed):
        torch.manual_seed(seed)
        m = rtx.MXFP8Linear(256, 256, device="cuda", dtype=torch.bfloat16, autotune="off")
        opt = optimizer(m, autotune="off")
        m.weight.grad = torch.randn_like(m.weight.contiguous())
        opt.step()
        opt.capture_step_()
        return opt, m.weight

    controls = {k: build(s) for k, s in zip("AB", (22, 71), strict=True)}
    arms = {k: build(s) for k, s in zip("AB", (22, 71), strict=True)}
    first, second = arms["A"][0], arms["B"][0]
    first.release_graph_()
    _move_moments(first, "cpu")
    stage = _alternate_moments(first, second, share_masters=share_masters)
    first.capture_step_()
    for key in "ABBABAABBAABABBA":
        opt, param = arms[key]
        ref, weight = controls[key]
        stage(key)
        param.grad.normal_()
        weight.grad.copy_(param.grad)
        opt.step(max_grad_norm=1.0)
        ref.step(max_grad_norm=1.0)
        for name, value in ref.state[weight].items():
            torch.testing.assert_close(opt.state[param][name], value, atol=0, rtol=0)
