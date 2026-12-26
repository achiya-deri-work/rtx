"""D512 zero-aware gradient packing, with unchanged model and optimizer."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import eden_dual_gradient as dual
from rtx.kernels import situ_eden_adjoint as adj

from . import compare_situ_local as local

job = local.job


class Guard(dual.DualGradient):
    zero_safe = True


class Zero(adj.Derivative):
    zero_safe = True


def run(opt, candidates, reverse):
    interleave = job.timing.interleave

    def compare(keys, order, create, validate):
        def make(key):
            if key in ("mx", "pairs"):
                return create(key)
            cls = {
                "zero": Zero,
                "corrected": adj.CorrectedDerivative,
                "dy": adj.Derivative,
                "all": adj.CorrectedDerivative,
            }[key]
            packed = Guard if key in ("all", "dy") else dual.DualGradient
            with (
                patch.object(adj, "Derivative", cls),
                patch.object(dual, "DualGradient", packed),
            ):
                return create("pairs")

        def check(arms):
            scores = validate({**arms, "x4": arms["pairs"]})
            scores.pop("x4")
            return scores

        return interleave(["mx", "pairs", *candidates], order, make, check)

    with patch.object(job.timing, "interleave", compare):
        return local.measure(512, opt, ["pairs"], reverse)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument("candidates", nargs="+")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    job.load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    job.dense.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args.opt, args.candidates, args.reverse)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
