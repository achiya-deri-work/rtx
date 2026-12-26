"""Training-only derivative interventions on the dense NVFP4 SiTU study.

Always execute the native NVFP4 forward. Compute the local Jacobian of a
parallel BF16 sublayer at the same input and replace just the requested VJP.
The hidden SiTU reference recomputes both preactivations. Never time this
diagnostic graph as an inference or training speed candidate.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from rtx.models.decoder import situ_glu

from . import train_eden_projection as train
from .eden_matrix import SEEDS, make_ids, parameters


class _Fork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, reference):
        ctx.reference = reference
        return x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, native, reference):
        return (reference if ctx.reference else native), None


class _Value(torch.autograd.Function):
    @staticmethod
    def forward(ctx, native, reference):
        return native.view_as(native)

    @staticmethod
    def backward(ctx, dy):
        return dy, dy


def split_vjp(native, reference, args, use_x, use_w):
    """Keep both gradient branches live at the custom op boundary."""
    forks = [_Fork.apply(a, use_x if i == 0 else use_w) for i, a in enumerate(args)]
    nv, bf = zip(*forks, strict=True)
    return _Value.apply(native(*nv), reference(*bf))


def reference_situ(x, gu, down):
    return linear(situ_glu(*linear(x, gu).chunk(2, dim=-1)), down)


def intervention(kind, scope):
    from rtx.experimental_situ_eden import situ_eden

    use_x = kind in ("dx", "both")
    use_w = kind in ("dw", "both")

    class Projection(train.Projection):
        def forward(self, x):
            if not self.training or self.mode != "fixed" or scope == "mlp":
                return super().forward(x)

            def nv(a, w):
                return train.eden_projection(
                    a, w, packing="fixed", joint_dy=True, k128=True
                )

            return split_vjp(nv, linear, (x.contiguous(), self.weight), use_x, use_w)

    class StackSiTU(train.StackSiTU):
        def forward(self, x):
            if not self.training or self.mode != "fixed" or scope == "attention":
                return super().forward(x)

            def nv(a, gu, w):
                return situ_eden(a, gu, w, schedule=self.schedule, rotation_size=16)

            args = (x, self.source.gate_up_proj.weight, self.source.down_proj.weight)
            return split_vjp(nv, reference_situ, args, use_x, use_w)

    return patch.multiple(train, Projection=Projection, StackSiTU=StackSiTU)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=("mx", "fixed", "dx", "dw", "both"))
    p.add_argument("--scope", choices=("all", "attention", "mlp"), default="all")
    p.add_argument("--model", default="dense32", choices=("dense32", "dense1024"))
    p.add_argument("--opt", default="muon", choices=("muon", "adamw"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--tokens", type=Path, required=True)
    a = p.parse_args()
    if a.steps < 1 or (a.arm in ("mx", "fixed") and a.scope != "all"):
        p.error("Invalid length or scoped control")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    precision = "mx" if a.arm == "mx" else "fixed"
    label = a.arm if a.scope == "all" else f"{a.scope}-{a.arm}"
    args = parameters(a.root / label, a.model, a.opt, precision, steps=a.steps)
    args.output.mkdir(parents=True, exist_ok=True)
    ids = make_ids(args, a.tokens, False)
    for seed in a.seeds:
        f = args.output / f"{precision}-{seed}.json"
        if f.exists():
            raise FileExistsError(f)
        if a.arm in ("mx", "fixed"):
            train.run(args, seed, ids)
        else:
            with intervention(a.arm, a.scope):
                train.run(args, seed, ids)
        r = json.loads(f.read_text())
        if r["records"][-1]["step"] != a.steps:
            raise ValueError("Incomplete split experiment")
        r.update(
            derivative_arm=label,
            split_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        f.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
        print("DONE", seed, label, flush=True)


if __name__ == "__main__":
    main()
