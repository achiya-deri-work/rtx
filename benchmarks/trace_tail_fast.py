"""Trace three warmed CUDA graph updates after verifying a phase-instrumented replay."""

import argparse

import numpy as np
import torch

from . import profile_tail_fast as perf


def run(args):
    raw = np.load(perf.job.TOKENS, mmap_mode="r")
    ids = torch.as_tensor(
        raw[: (perf.STEPS + 10) * args.batch * 513].astype(np.int64), device="cuda"
    ).reshape(-1, args.batch, 513)
    runner = perf.Runner(args.mode, args, ids)
    for _ in range(6):
        runner.advance()
    runner.rng = torch.cuda.get_rng_state()
    print("VERIFIED", runner.phases()["median"], flush=True)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(3):
        runner.advance()
        torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    if not torch.stack(runner.rows).isfinite().all():
        raise ValueError("Nonfinite update")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("mx", "nv"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="muon")
    p.add_argument("--compile", choices=("common", "eager", "fused"), default="common")
    p.add_argument("--fast-heads", action="store_true")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--shape", nargs=4, type=int, default=(512, 1280, 16, 64))
    args = p.parse_args()
    args.layout = perf.layers.Layout(*args.shape)
    args.seed = 713
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args)
