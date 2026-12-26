"""Matched D512 masked-encoder training, changing only down dW preconditioning."""

import argparse
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import dense_token_balance as src
from . import masked_down_source as study

parent = study.parent
split = study.split
train = study.train


def hashes():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                src.__file__,
                src.base.__file__,
                parent.__file__,
                study.__file__,
                study.trace.__file__,
            ),
        )
    }


def trial(*args):
    result = parent._trial(*args)
    result["study"] = hashes()
    return result


def build(a, key):
    model = parent.build(a, key)
    assert len(model.layers) == 6
    for i, layer in enumerate(model.layers):
        if a.grad in ("early", "late"):
            layer.mlp.mode = (
                "balanced" if (i < 2 if a.grad == "early" else i >= 4) else "nn"
            )
    return model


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
        patch.object(parent, "source", src),
        patch.object(split, "GRADS", src.MODES),
        patch.object(split, "build", build),
        patch.object(split, "trial", trial),
    ):
        for seed in args.seeds:
            split.run(args.opt, seed, args.out)
            gc.collect()
