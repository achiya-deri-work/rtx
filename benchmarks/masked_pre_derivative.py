"""Diagnostic only. Isolate SiTU's derivative point with all gradient GEMMs NVFP4.

Compute a second BF16 gate/up projection for the Jacobian only. Never use
this duplicated forward path as a speed measurement or public default.
"""

import argparse
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import dense_partner_source as source
from . import masked_partner_source as parent

eden = source.eden
split = parent.split
train = parent.train
MODES = ("nn", "pre")


def replacement(x, g):
    # Native saved pre is a contiguous array of gate/up pairs in 8x8 tiles.
    m, _ = x.shape
    h = g.shape[0] // 2
    y = torch.nn.functional.linear(x, g)
    return (
        y.view(m // 8, 8, 2, h // 8, 8)
        .permute(0, 3, 1, 4, 2)
        .contiguous()
        .view(m, h * 2)
    )


class AtBF16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan):
        capture = source._Capture()
        out = eden._SiTU.forward(capture, x, g, w, 0.5, plan, False, None)
        r, pre, *packed = capture.saved
        alt = replacement(x, g)
        assert pre.shape == alt.shape and pre.dtype == alt.dtype == torch.bfloat16
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.plan, ctx.dx_panel, ctx.experts, ctx.joint_peaks = plan, 0, 1, True
        ctx.save_for_backward(r, alt, *packed)
        return out

    backward = staticmethod(eden._SiTU.backward)


def situ(x, g, w, schedule, mode):
    if mode == "nn" or not torch.is_grad_enabled():
        return eden.situ_eden(x, g, w, schedule=schedule, rotation_size=16)
    assert (
        mode == "pre"
        and schedule.joint_peaks
        and schedule.joint_dy
        and schedule.batch_draws
    )
    flat, plan = eden._arguments(x, g, w, 0.5, 16, False, schedule)
    plan = eden._DenseRotationPlan(
        **{key: getattr(plan, key) for key in eden._DENSE_FIELDS}
    )
    return AtBF16.apply(flat, g, w, plan).view_as(x)


class Dense(train.Dense):
    def forward(self, x):
        return situ(
            x, self.gate_up_proj.weight, self.down_proj.weight, self.plan, self.mode
        )


def build(a, key):
    model = train.build(a, key)
    for layer in model.layers:
        layer.mlp = Dense(layer.mlp, False, a.plans["situ"])
        layer.mlp.mode = a.grad
    return model


def trial(*args):
    result = parent._trial(*args)
    result["study"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(Path, (__file__, source.__file__, parent.__file__, split.__file__))
    }
    return result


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
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(split, "GRADS", MODES),
        patch.object(split, "build", build),
        patch.object(split, "trial", trial),
    ):
        for seed in train.SEEDS:
            split.run(args.opt, seed, args.out)
            gc.collect()
