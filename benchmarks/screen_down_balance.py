"""Isolate within-RHT row imbalance on the frozen SiTU down product."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import measure_down_operands as probe

eden = probe.eden
train = probe.train


def relative_peak(x):
    u = x.view(-1, 16)
    return (u / u.amax(1, keepdim=True).clamp_min(1e-30)).clamp_min(2**-16).view(-1)


def balance(z, y):
    return (relative_peak(z) / relative_peak(y)).sqrt().clamp(1 / 16, 16)


def spread(y, z):
    # Ratio between the energy of all pairings after uniform mixing
    # within a 16-token group and the energy of the matched rows.
    a = y.float().square().sum(1).double().view(-1, 16)
    b = z.float().square().sum(1).double().view(-1, 16)
    return ((a.mean(1) * b.mean(1)).sum() / (a * b).mean(1).sum()).sqrt()


@torch.no_grad()
def local(layer, x, dy):
    g, w = layer.gate_up_proj.weight, layer.down_proj.weight
    x = x.reshape(-1, x.shape[-1]).contiguous()
    dy = dy.reshape_as(x).contiguous()
    m = x.shape[0]
    h = w.shape[1]
    cap = probe.src.base._Capture()
    plan = eden._DenseRotationPlan(
        **{k: getattr(layer.plan, k) for k in eden._DENSE_FIELDS}
    )
    eden._SiTU.forward(cap, x, g, w, 0.5, plan, False, None)
    _, pre, *packed = cap.saved
    gu = pre.view(m // 8, h // 8, 8, 8, 2).transpose(1, 2).reshape(m, h, 2)
    z = probe.situ_glu(*gu.float().unbind(-1))
    zq = probe.decode(*packed[9:12])
    ref = dy.float().T @ z
    sw, sx = torch.rand(2, 128, device=x.device).unbind()
    _, tx, _, tw, _ = eden._dual_peaks(dy, sx, sw)
    rx, rw = (
        torch.rand_like(tx, dtype=torch.float32),
        torch.rand_like(tw, dtype=torch.float32),
    )
    zp = zq.abs().amax(1)
    scale = (
        packed[10]
        .float()
        .view(m // 128, h // 128, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(m, h // 16)
    )
    sp = scale.amax(1)
    yp = dy.float().abs().amax(1)
    sr = scale.norm(dim=1)
    yr = dy.float().norm(dim=1)
    unit = torch.ones_like(yp)
    choices = {
        "nn": unit,
        "y": balance(unit, yp),
        "z": balance(sp, unit),
        "peaks": balance(zp, yp),
        "proxy": balance(sp, yp),
        "energy": balance(zq.norm(dim=1), yr),
        "rms": balance(sr, yr),
        "pow2": 2 ** balance(sp, yp).log2().round(),
        "zmax": relative_peak(sp).clamp_min(1 / 16),
        "ymax": 1 / relative_peak(yp).clamp_min(1 / 16),
    }
    results = {"spread": spread(dy, zq)}
    for name, factor in choices.items():
        y = (dy.float() * factor[:, None]).bfloat16()
        _, tx, q, tw, peak = eden._dual_peaks(y, sx, sw)
        first = [*packed[6:9], sx, tx, peak[:1], rx]
        second = [zq.bfloat16(), factor, packed[11], sw, tw, peak[1:], rw]
        if name == "nn":
            native = probe.src.base._native(
                first,
                [*packed[9:12], sw, tw, peak[1:], rw],
                1,
                "projection",
                plan.down_tile,
                plan.z_tile,
                joint_tile=plan.joint_tile,
            )
        # The first output product is discarded. Only the second partner
        # and its gradient scales enter the down dW product.
        b, sb, sa, f = probe.src.base._pair(first, second)[4:]
        if name == "nn":
            for before, after in zip(native[4:], (b, sb, sa, f), strict=True):
                assert torch.equal(before.view(torch.uint8), after.view(torch.uint8))
        grad = eden._product(
            q, b, sa, sb, f, [], plan.down_dw_tile, plan.adjoint_warps, False, 1, 16
        )[0].float()
        results[name] = probe.relative(grad, ref)
        results[name + "_mix"] = spread(y, zq / factor[:, None])
        results[name + "_pre"] = probe.relative(
            y.float().T @ (zq / factor[:, None]), dy.float().T @ zq
        )
    # Recheck the earlier reconstruction intervention as a second control.
    _, tx, q, tw, peak = eden._dual_peaks(dy, sx, sw)
    first = [*packed[6:9], sx, tx, peak[:1], rx]
    b, sb, sa, f = probe.src.pair(
        first, [pre, packed[11], packed[11], sw, tw, peak[1:], rw], True
    )[4:]
    results["both_local"] = probe.relative(
        eden._product(
            q, b, sa, sb, f, [], plan.down_dw_tile, plan.adjoint_warps, False, 1, 16
        )[0].float(),
        ref,
    )
    results["nn_local"] = results["nn"]
    values = torch.stack(list(results.values()))
    assert torch.isfinite(values).all()
    return dict(zip(results, values.tolist(), strict=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    assert not torch.backends.cuda.matmul.allow_tf32
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(probe, "local", local),
    ):
        for seed in train.SEEDS:
            result = probe.run(args.opt, seed)
            result["source"][Path(__file__).name] = sha256(
                Path(__file__).read_bytes()
            ).hexdigest()
            with (args.out / f"balance_{args.opt}{seed}.json").open("x") as f:
                json.dump(result, f, allow_nan=False)
