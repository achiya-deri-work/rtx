"""Finish the 2x3 forward versus local-gradient study on the same Muon cohort."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from rtx.experimental_mxfp8_glu import saved_situ
from rtx.experimental_situ_eden import situ_eden

from . import eden_gradient_split as split
from . import train_eden_projection as train
from .eden_matrix import SEEDS, make_ids, parameters

# Labels are forward / local derivative. Reuse the three audited cells
# produced by eden_gradient_split. Never overwrite their source or records.
EXTRA = {"mx-bf": ("mx", "bf"), "mx-nv": ("mx", "nv"), "nv-mx": ("fixed", "mx")}


def crossed(arm, mx, nv, bf, args):
    if arm == "mx-bf":
        return split.split_vjp(mx, bf, args, True, True)
    if arm == "mx-nv":
        return split.split_vjp(mx, nv, args, True, True)
    if arm == "nv-mx":
        return split.split_vjp(nv, mx, args, True, True)
    raise ValueError("Missing forward/derivative combination")


def intervention(arm):
    class Projection(train.Projection):
        def __init__(self, layer, mode, stack=False, compact_o=False, tokens=8192):
            if not stack or compact_o:
                raise ValueError("Expected the standard stacked projection schedule")
            super().__init__(layer, "mx", stack, compact_o, tokens)
            self.mode = mode

        def forward(self, x):
            if not self.training:
                return super().forward(x)

            def mx(a, w):
                return train.mxfp8_linear(
                    a, w, autotune=False, dynamic_config=self.f, backward_config=self.b
                )

            def nv(a, w):
                return train.eden_projection(
                    a, w, packing="fixed", joint_dy=True, k128=True
                )

            return crossed(arm, mx, nv, linear, (x.contiguous(), self.weight))

    class StackSiTU(train.StackSiTU):
        def forward(self, x):
            if not self.training:
                return super().forward(x)

            def mx(a, gu, w):
                return saved_situ(a.view(-1, a.shape[-1]), gu, w).view_as(a)

            def nv(a, gu, w):
                return situ_eden(a, gu, w, schedule=self.schedule, rotation_size=16)

            args = (x, self.source.gate_up_proj.weight, self.source.down_proj.weight)
            return crossed(arm, mx, nv, split.reference_situ, args)

    return patch.multiple(train, Projection=Projection, StackSiTU=StackSiTU)


def fingerprint():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=EXTRA)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    precision, derivative = EXTRA[a.arm]
    args = parameters(a.root / a.arm, "dense32", "muon", precision)
    args.output.mkdir(parents=True, exist_ok=True)
    ids = make_ids(args, a.tokens, False)
    parent = hashlib.sha256(Path(split.__file__).read_bytes()).hexdigest()
    for seed in a.seeds:
        f = args.output / f"{precision}-{seed}.json"
        if f.exists():
            raise FileExistsError(f)
        control = json.loads(
            (a.root / precision / "dense32" / "muon" / f.name).read_text()
        )
        if (
            control["recipe_id"] != args.recipe_id
            or control["split_source"] != parent
            or control["records"][-1]["step"] != args.steps
        ):
            raise ValueError("Expected matching completed native control")
        with intervention(a.arm):
            train.run(args, seed, ids)
        r = json.loads(f.read_text())
        for key in (
            "init_hash",
            "tokens_hash",
            "train_hash",
            "validation_hash",
            "device",
            "optim_recipe",
            "recipe_id",
            "torch",
        ):
            if r[key] != control[key]:
                raise ValueError(f"Changed {key}")
        if (
            r["records"][0] != control["records"][0]
            or r["records"][-1]["step"] != args.steps
        ):
            raise ValueError("Incomplete run or initial readout drift")
        r.update(
            derivative_arm=a.arm,
            local_gradient=derivative,
            split_source=parent,
            cross_source=fingerprint(),
        )
        f.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
        print("DONE", seed, a.arm, flush=True)


if __name__ == "__main__":
    main()
