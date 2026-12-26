"""Study the source of RHT16 partners within the matched D512 masked runs."""

import argparse
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import dense_partner_source as source
from . import masked_precision_gradients as split

train = split.train
MODES = ("nn", "x", "w", "wx")


class Dense(train.Dense):
    def forward(self, x):
        return source.situ(
            x, self.gate_up_proj.weight, self.down_proj.weight, self.plan, self.mode
        )


def build(a, key):
    assert key == "publish"
    model = train.build(a, key)
    for layer in model.layers:
        layer.mlp = Dense(layer.mlp, False, a.plans["situ"])
        layer.mlp.mode = a.grad
    return model


_trial = split.trial


def trial(*args):
    result = _trial(*args)
    result["study"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(source.__file__))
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
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
        source.study(),
        patch.object(split, "GRADS", MODES),
        patch.object(split, "build", build),
        patch.object(split, "trial", trial),
    ):
        for seed in args.seeds:
            split.run(args.opt, seed, args.out)
            gc.collect()
