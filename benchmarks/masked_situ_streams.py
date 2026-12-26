"""Masked D512 training with independently fixed dX and dW RHT signs."""

import argparse
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import masked_partner_source as parent

split = parent.split
train = parent.train
eden = parent.source.eden
MODES = ("nn", "fixed", "fixed_dx", "fixed_dw", "plain", "nearest")


class _Choice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan, mode, fixed):
        cap = parent.source._Capture()
        out = eden._SiTU.forward(cap, x, g, w, 0.5, plan, False, None)
        ctx.plan, ctx.mode = plan, mode
        ctx.save_for_backward(*cap.saved, fixed)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        plan = ctx.plan
        r, pre, *packed, fixed = ctx.saved_tensors
        a, b, w, z = packed[:3], packed[3:6], packed[6:9], packed[9:]
        dy = dy.contiguous()
        n, p = dy.numel() // 16, pre.numel() // 16
        coin, rw, rx, rgx, rgw = torch.rand(
            512 + 2 * (n + p), device=dy.device, dtype=torch.float32
        ).split((512, n, n, p, p))
        sw, sx, sgx, sgw = coin.view(4, 128).unbind()
        if ctx.mode in ("fixed", "plain", "fixed_dx"):
            sx, sgx = fixed[1], fixed[2]
        if ctx.mode in ("fixed", "plain", "fixed_dw"):
            sw, sgw = fixed[0], fixed[3]
        if ctx.mode == "nearest":
            rw, rx, rgx, rgw = [torch.full_like(t, 0.5) for t in (rw, rx, rgx, rgw)]
        row, rt, col, ct, high = eden._dual_peaks(dy, sx, sw)
        dx_max, dw_max = high.split(1)
        down = eden._join_pair(
            [*w, sx, rt, dx_max, rx.view_as(rt)],
            [*z, sw, ct, dw_max, rw.view_as(ct)],
            1,
            "projection",
            plan.down_tile,
            plan.z_tile,
            joint_tile=plan.joint_tile,
        )
        mm = eden._backward_mm
        dd = mm(
            (col, ct),
            z,
            sw,
            "partner_z",
            rw,
            plan,
            plan.z_tile,
            plan.down_dw_tile,
            maximum=dw_max,
            prepared=down[4:],
        )[0]
        qx, tx, qw, tw = mm(
            (row, rt),
            w,
            sx,
            "partner_z",
            rx,
            plan,
            plan.down_tile,
            "adjoint_paired_wide",
            r,
            pre,
            sgx,
            sgw,
            maximum=dx_max,
            prepared=down[:4],
        )
        mx, mw = eden._gradient_peaks(tx, tw).split(1)
        gu = eden._join_pair(
            [*b, sgx, tx, mx, rgx.view_as(tx)],
            [*a, sgw, tw, mw, rgw.view_as(tw)],
            1,
            "gate_up",
            plan.gu_tile,
            plan.x_tile,
            joint_tile=plan.joint_tile,
        )
        dx = mm(
            (qx, tx),
            b,
            sgx,
            "partner_z_gu",
            rgx,
            plan,
            plan.gu_tile,
            "row_restore",
            r,
            maximum=mx,
            prepared=gu[:4],
        )[0]
        dg = mm(
            (qw, tw),
            a,
            sgw,
            "partner_z",
            rgw,
            plan,
            plan.x_tile,
            plan.gu_dw_tile,
            maximum=mw,
            prepared=gu[4:],
        )[0]
        return dx, dg, dd, None, None, None


def situ(x, g, w, schedule, mode, fixed):
    if not torch.is_grad_enabled():
        return eden.situ_eden(x, g, w, schedule=schedule, rotation_size=16)
    flat, plan = eden._arguments(x, g, w, 0.5, 16, False, schedule)
    assert mode in MODES and x.requires_grad and g.requires_grad and w.requires_grad
    assert (
        plan.gate_path == "tma"
        and plan.adjoint_path == "paired_wide"
        and plan.row_restore
    )
    assert (
        plan.joint_tile == "64x32x128"
        and plan.joint_peaks
        and plan.joint_dy
        and plan.batch_draws
        and plan.joint_round
    )
    assert flat.shape[1] == 512 and w.shape == (512, 1280)
    plan = eden._DenseRotationPlan(
        **{key: getattr(plan, key) for key in eden._DENSE_FIELDS}
    )
    return _Choice.apply(flat, g, w, plan, mode, fixed).view_as(x)


class Dense(train.Dense):
    def forward(self, x):
        return situ(
            x,
            self.gate_up_proj.weight,
            self.down_proj.weight,
            self.plan,
            self.mode,
            self.fixed,
        )


def build(a, key):
    m = train.build(a, key)
    assert key == "publish" and len(m.layers) == 6 and a.grad in MODES
    gen = torch.Generator(device="cuda").manual_seed(100000 + a.seed)
    for layer in m.layers:
        mlp = Dense(layer.mlp, False, a.plans["situ"])
        mlp.mode = a.grad
        fixed = torch.rand((4, 128), device="cuda", generator=gen)
        if a.grad == "plain":
            fixed.fill_(1)
        mlp.register_buffer("fixed", fixed, persistent=False)
        layer.mlp = mlp
    return m


def hashes():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path, (__file__, parent.__file__, parent.source.__file__, split.__file__)
        )
    }


def trial(*args):
    result = parent._trial(*args)
    result["study"] = hashes()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=128),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(split, "GRADS", args.modes),
        patch.object(split, "build", build),
        patch.object(split, "trial", trial),
    ):
        for seed in args.seeds:
            split.run(args.opt, seed, args.out)
            gc.collect()
