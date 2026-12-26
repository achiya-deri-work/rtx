"""Matched D512 head-wise Muon comparisons with selective MXFP8 forward."""

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_mx_gate as gate
from . import train_tail_gate as train

study, job = train.study, train.job
DEST = study.ROOT / "mixed"
CASES = ("gate", "vo", "both")
original = gate.tail.Linear.forward
base_source = train.source


def source():
    h = sha256(base_source().encode())
    for p in (
        __file__,
        gate.__file__,
        "rtx/kernels/situ_eden_gate.py",
        "rtx/kernels/pingpong.py",
        "rtx/kernels/mxfp8_quant.py",
        "rtx/experimental_situ_eden.py",
    ):
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def mx_vo(mod, x):
    if mod.common:
        return original(mod, x)
    if mod.precision != "nv" or mod.weight.shape not in ((1536, 512), (512, 512)):
        raise ValueError("Expected ordinary NVFP4 projections")
    x = x.contiguous()
    return gate.tail.TailAttention.apply(x.view(-1, 512), mod.weight, "mx").view(
        *x.shape[:-1], -1
    )


@contextmanager
def policy(model, case):
    if case not in CASES:
        raise ValueError(case)
    with (
        gate.policy() if case in ("gate", "both") else nullcontext(),
        patch.object(gate.tail.Linear, "forward", mx_vo)
        if case in ("vo", "both")
        else nullcontext(),
    ):
        yield


@contextmanager
def experiment():
    # Reuse the frozen paired-control validation, reporting and RNG checks.
    with (
        patch.object(train, "source", source),
        patch.object(train, "DEST", DEST),
        patch.object(train.gain, "policy", policy),
    ):
        yield


def run(cases, shard):
    with experiment():
        if shard is None:
            for case in cases:
                train.report(case)
            return
        study.tail_grid.setup()
        train.h.tail_margins.check(study.ROOT)
        with torch.cuda.stream(torch.cuda.Stream()):
            ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
            for case in cases:
                (DEST / case).mkdir(exist_ok=True, parents=True)
                for seed in study.SEEDS[shard::2]:
                    train.train(case, seed, ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+", choices=CASES)
    p.add_argument("--shard", type=int, choices=(0, 1))
    args = p.parse_args()
    run(args.cases, args.shard)
