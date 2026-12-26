"""Which SiTU blocks benefit from higher precision on the masked D512 encoder?"""

import argparse
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import dense_token_balance as balance
from . import masked_gate_grid as grid
from . import masked_gradient_paths as paths

split = grid.split
train = grid.train
src = grid.src
eden = grid.eden

MODES = (
    "nn",
    "mx_first",
    "mx_last",
    "near_first",
    "near_last",
    "joint_first",
    "joint_all",
)
TIMED = ("mx", "nn", "near_first", "near_last", "joint_first", "joint_all", "near_all")
REPLAY = (
    "nn",
    "mx_first",
    "mx_last",
    "mx_all",
    "save_first",
    "save_last",
    "save_all",
    "both_first",
    "both_all",
)


def selection(mode, i):
    if not 0 <= i < 6 or mode not in MODES + TIMED[1:] + REPLAY:
        raise ValueError((mode, i))
    if mode == "nn":
        return mode
    rule, group = mode.split("_")
    if group == "first" and i >= 2 or group == "last" and i < 4:
        return "nn"
    return rule


class _Joint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan):
        return src._GridSiTU.forward(ctx, x, g, w, plan, "near", "near")

    backward = staticmethod(balance._Balanced.backward)


class Dense(train.Dense):
    def forward(self, x):
        g, w = self.gate_up_proj.weight, self.down_proj.weight
        if self.rule == "near":
            return src.situ(x, g, w, self.plan, "near", "near")
        flat, plan = eden._arguments(x, g, w, 0.5, 16, False, self.plan)
        assert flat.shape == (8192, 512) and w.shape == (512, 1280)
        assert (
            plan.linear_pack
            and plan.gate_path == "tma"
            and plan.adjoint_path == "paired_wide"
        )
        assert plan.row_restore and plan.joint_tile == "64x32x128"
        assert (
            plan.joint_peaks and plan.joint_dy and plan.batch_draws and plan.joint_round
        )
        plan = eden._DenseRotationPlan(
            **{key: getattr(plan, key) for key in eden._DENSE_FIELDS}
        )
        if self.rule == "joint":
            return _Joint.apply(flat, g, w, plan).view_as(x)
        # Isolate the changed backward saves on a frozen native forward.
        assert self.rule in ("save", "both")
        op = _Joint if self.rule == "both" else src._GridSiTU
        extra = () if self.rule == "both" else ("near", "near")
        nv = eden.situ_eden(x, g, w, schedule=self.plan, rotation_size=16)
        alt = op.apply(flat, g, w, plan, *extra).view_as(x)
        return split.phase.Value.apply(nv.detach(), alt)


def build(a, key):
    assert key == "publish"
    m = train.build(a, key)
    assert len(m.layers) == 6
    for i, layer in enumerate(m.layers):
        rule = selection(a.grad, i)
        if rule == "nn":
            continue
        if rule == "mx":
            mixed = train.Dense(layer.mlp, True, a.plans["situ"])
            mlp = paths.SiTU(mixed, a.plans["situ"]["nv"], False, True)
            mlp.use_x = mlp.use_gate = True
            mlp.use_down = False
            layer.mlp = mlp
        else:
            layer.mlp = Dense(layer.mlp, False, a.plans["situ"])
            layer.mlp.rule = rule
    return m


def hashes():
    return {
        **grid.hashes(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    balance.__file__,
                    paths.__file__,
                    paths._Fork.forward.__code__.co_filename,
                    split.phase.__file__,
                ),
            )
        },
    }


def trial(*args):
    result = grid.trial(*args)
    result["study"] = hashes()
    return result


def main():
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
        patch.object(grid, "build", build),
        patch.object(split, "build", build),
        patch.object(split, "GRADS", args.modes),
        patch.object(split, "trial", trial),
    ):
        for seed in args.seeds:
            split.run(args.opt, seed, args.out)
            gc.collect()


if __name__ == "__main__":
    main()
