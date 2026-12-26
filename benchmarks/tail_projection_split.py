"""Separate QKV from O while keeping SiTU in NVFP4 on the 16-block decoder."""

import argparse
import json
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_tail_precision as bench
from . import tail_margins
from . import tail_precision as study

# QKV, O, SiTU in that order, in both passes.
SPLIT = {"nv_qkv": ("nv", "mx", "nv"), "nv_o": ("mx", "nv", "nv")}
job = study.job


def source():
    return sha256(Path(__file__).read_bytes() + study.source().encode()).hexdigest()


@contextmanager
def experiment():
    configure = study._configure
    read = study.read

    def build(model, arm):
        if arm not in SPLIT:
            return configure(model, arm)
        for block in model.layers:
            a = block.self_attn
            for name, precision in zip(
                ("qkv_proj", "out_proj"), SPLIT[arm][:2], strict=True
            ):
                old = getattr(a, name)
                if type(old) is not job.tail.Linear or old.precision != "nv":
                    raise ValueError("Expected NVFP4 projections")
                if precision == "mx":
                    setattr(
                        a,
                        name,
                        study.layers.Projection(old, "mx", stack=True, tokens=4096),
                    )
            if (
                type(block.mlp) is not job.tail.MLP
                or block.mlp.mode != "fixed"
                or block.mlp.precision != "nv"
            ):
                raise ValueError("Expected NVFP4 SiTU")
        return model

    def checked(root, arm, seed):
        r = read(root, arm, seed)
        if arm in SPLIT and r["split_source"] != source():
            raise ValueError("Split recipe changed")
        return r

    with (
        patch.dict(study.ARMS, SPLIT),
        patch.object(study, "_configure", build),
        patch.object(study, "read", checked),
    ):
        yield


def train(root, arm, seed, ids):
    path = root / f"{arm}-{seed}.json"
    ref = study.read(root, "nv_situ", seed)
    if ref["board"] != job.board():
        raise ValueError("Expected the original board")
    if path.exists():
        study.match(study.read(root, arm, seed), ref)
        return
    start = time.monotonic()
    with study.recipe():
        r = job.train(study.CONFIG, arm, seed, ids)
    r.update(
        worker=study.source(),
        families=SPLIT[arm],
        elapsed=time.monotonic() - start,
        split_source=source(),
    )
    study.match(r, ref)
    if r["final"] in (r["init"], ref["final"], study.read(root, "pre", seed)["final"]):
        raise ValueError("Unexpected final weights")
    with path.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--time", action="store_true")
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    args = p.parse_args()
    study.tail_grid.setup()
    tail_margins.check(args.root)
    with experiment(), torch.cuda.stream(torch.cuda.Stream()):
        if args.time:
            args.seed = study.SEEDS[args.shard]
            for arm in list(SPLIT)[:: 1 - 2 * args.shard]:
                args.arm = arm
                with study.recipe():
                    bench.run(args)
        else:
            ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
            for i, seed in enumerate(study.SEEDS[args.shard :: 2]):
                for arm in list(SPLIT)[:: 1 - 2 * (args.shard ^ i)]:
                    train(args.root, arm, seed, ids)


if __name__ == "__main__":
    main()
