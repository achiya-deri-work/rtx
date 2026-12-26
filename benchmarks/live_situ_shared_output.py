"""Time the compiled E128 shared output and residual fusion through logging."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_live_loop as pair
from . import report_situ_live_loop as report
from .situ_shared_output import SharedOutput

ROOT = pair.ROOT / "shared_dx" / "output"


def signatures():
    paths = (
        "benchmarks/live_situ_shared_output.py",
        "benchmarks/compare_situ_shared_output.py",
        "benchmarks/situ_shared_output.py",
        "benchmarks/situ_shared_dx.py",
        "rtx/kernels/mxfp8_moe_token_reduce.py",
        "rtx/experimental_situ_moe.py",
    )
    return {p: pair.signature(Path(p)) for p in paths}


def run(opt, path):
    if path.exists():
        raise FileExistsError(path)
    vector, lanes = (8, 16) if opt == "muon" else (4, 32)
    with patch.object(
        pair.live.study.inline,
        "TrainingSeeds",
        partial(SharedOutput, vector=vector, lanes=lanes),
    ):
        data = pair.run(opt)
    report.audit(data, opt)
    assert data["counts"]["shared_dx"] == data["counts"]["shared_output"] == 4
    data.update(vector=vector, lanes=lanes, fusion=signatures())
    pair.control.write(path, data)
    for clock in ("gpu_ms", "train_ms", "wall_ms"):
        print(report.by_clock(data, clock), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a.opt, a.out)
