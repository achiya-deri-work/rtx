"""Current peak semantics and native pack equivalence for the two SiTU prenorms."""

import json
from pathlib import Path

import pytest
import torch

from benchmarks import profile_tail_situ_norm as profile
from benchmarks import tail_prenorm as pre
from benchmarks import tail_situ_norm as situ

ROOT = (
    Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/tail/precision/batch/speed"
)
CASES = ("d512-m8-1.json", "d1024-m32-0.json")
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize("name", CASES)
def test_selected(name):
    record = json.loads((ROOT / name).read_text())
    assert profile.selected(record, "mx") in situ.mx.GATE_TILES
    plan = profile.selected(record, "nv")
    assert plan.gate_path == "tma" and plan.rotation_size == 16 and plan.joint_peaks


@gpu
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("mode", ("mx", "nv"))
def test_activations(name, mode):
    record = json.loads((ROOT / name).read_text())
    plan = profile.selected(record, mode)
    k = record["setup"]["layout"]["width"]
    h = 5 * k // 2
    m = 2048
    torch.manual_seed(829)

    def rand(*size):
        return torch.randn(size, device="cuda").bfloat16()

    x, g, w, d = rand(m, k), rand(k), rand(2 * h, k) * 0.02, rand(k, h) * 0.005
    x[:16] = 0
    x[18:32] *= 1e-6
    x[-1, -1] = 64
    g[:32] = 0
    g[-1] = 1.25
    z, inv, *_ = pre._produce(x, g, w[: 3 * k], "base")
    if mode == "nv":
        for compiled in (False, True):
            r, ones, f = situ.nv._peaks(z, w, d, 0.5, compiled)
            q, s = situ.nv._prepare(z, [f[:1], r], "linear_native_row")
            actual = situ._nv_input(x, g, w, d, compiled)
            for a, b in zip(actual, (inv, r, ones, f, q, s), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    else:
        ri, q, s = situ._mx_input(x, g)
        assert torch.equal(ri, inv)
        ref = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        scales = torch.empty_like(s)
        policy = situ.mx._policy(m, k, h, k, plan)
        pre.fp8.compile_mxfp8_quant(
            m, k, policy.gate_prequant.quant, _byte_scales=True
        )(z, ref, scales)
        assert torch.equal(ref.view(torch.uint8), q)
        assert torch.equal(scales, s)

    args = tuple(t.requires_grad_() for t in (x, g, w, d))
    dy = rand(m, k) * 0.01
    for fused in (False, True):
        torch.cuda.manual_seed(142)
        if fused:
            y = situ.project(x, g, w, d, plan)
        else:
            a = pre._Norm.apply(x, g, w[: 3 * k].detach(), "base")[0]
            y = (
                situ.mx.saved_situ(a, w, d, gate_tile=plan)
                if mode == "mx"
                else situ.nv.situ_eden(a, w, d, schedule=plan, rotation_size=16)
            )
        result = (y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state())
        if not fused:
            control = result
        else:
            for a, b in zip(result, control, strict=True):
                assert torch.isfinite(a).all() and torch.equal(a, b)
