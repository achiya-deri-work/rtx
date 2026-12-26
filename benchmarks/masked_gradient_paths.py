"""Which D512 local SiTU derivatives and propagated dX paths change learning?"""

import argparse
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import masked_precision_gradients as split
from .eden_gradient_split import _Fork, _Value

train = split.train
MODES = ("nn", "gate_up", "down", "mlp_dx", "attention_dx", "gate_up_dx")
_trial = split.trial


class SiTU(split.phase.SiTU):
    """Run both VJPs, selecting exactly one gradient per tensor."""

    def forward(self, x):
        xn, xm = _Fork.apply(x, self.use_x)
        gn, gm = _Fork.apply(self.gate_up_proj.weight, self.use_gate)
        dn, dm = _Fork.apply(self.down_proj.weight, self.use_down)
        nv = train.situ_eden(xn, gn, dn, schedule=self.nv, rotation_size=16)
        mx = train.saved_situ(xm.flatten(0, 1), gm, dm, **self.mx).view_as(x)
        return _Value.apply(nv, mx)


def build(a, key):
    assert key == "publish" and a.grad in MODES
    model = train.build(a, "mx")
    for layer in model.layers:
        for role in ("qkv", "out"):
            name = role + "_proj"
            att = layer.self_attn
            proj = split.Linear(getattr(att, name), a.plans[role]["nv"], False, True)
            proj.use_x, proj.use_w = a.grad == "attention_dx", False
            setattr(att, name, proj)
        mlp = SiTU(layer.mlp, a.plans["situ"]["nv"], False, True)
        mlp.use_x = a.grad in ("mlp_dx", "gate_up_dx")
        mlp.use_gate = a.grad in ("gate_up", "gate_up_dx")
        mlp.use_down = a.grad == "down"
        layer.mlp = mlp
    return model


def trial(*args):
    result = _trial(*args)
    result["study"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                split.__file__,
                split.phase.__file__,
                _Fork.forward.__code__.co_filename,
            ),
        )
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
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
        patch.object(split, "GRADS", MODES),
        patch.object(split, "build", build),
        patch.object(split, "trial", trial),
    ):
        for seed in args.seeds:
            split.run(args.opt, seed, args.out)
            gc.collect()
