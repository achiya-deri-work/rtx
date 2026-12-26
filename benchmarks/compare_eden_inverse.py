"""Paired bidirectional D512 screen of exact E8M4 normalization schedules."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import eden_dual_gradient as dual
from rtx.kernels import situ_eden
from rtx.kernels import situ_eden_adjoint as adj

from . import compare_situ_local as local
from .situ_scale_rz import scale_rz


class FastAdjoint(adj.CorrectedDerivative):
    two_term = True


class FastGradient(dual.GuardedDualGradient):
    two_term = True


class DirectedAdjoint(adj.CorrectedDerivative):
    pass


class DirectedGradient(dual.GuardedDualGradient):
    pass


class BothAdjoint(FastAdjoint):
    pass


class BothGradient(FastGradient):
    pass


def trace(keys, reverse, create, validate):
    arms = {key: create(key) for key in ("guard", "split", "rz", "combined")}
    assert all(arm.cursor == 12 for arm in arms.values())
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for key, arm in arms.items():
        prefix = "inverse" if key in ("guard", "split") else "directed"
        with torch.cuda.nvtx.range(prefix + "_" + key):
            arm.advance(12)
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert all(arm.cursor == 24 for arm in arms.values())
    return {"scores": validate(arms), "history": {k: a.history for k, a in arms.items()}}


def measure(opt, reverse, profile=False):
    timing = local.job.timing
    interleave = trace if profile else timing.interleave

    def compare(_, order, create, validate):
        variants = {
            "split": (FastAdjoint, FastGradient),
            "rz": (DirectedAdjoint, DirectedGradient),
            "combined": (BothAdjoint, BothGradient),
        }

        def make(key):
            if key == "mx":
                return create("mx")
            with ExitStack() as ctx:
                if key in variants:
                    deriv, incoming = variants[key]
                    ctx.enter_context(patch.object(adj, "CorrectedDerivative", deriv))
                    ctx.enter_context(
                        patch.object(dual, "GuardedDualGradient", incoming)
                    )
                if key in ("rz", "combined"):
                    ctx.enter_context(
                        patch.object(situ_eden, "producer_scale_rtz4", scale_rz)
                    )
                return create("guard_both")

        def check(arms):
            # The original harness uses x4 and both as control aliases.
            result = validate({**arms, "x4": arms["guard"]})
            result.pop("x4")
            return result

        return interleave(["mx", "guard", *variants], order, make, check)

    with patch.object(timing, "interleave", compare):
        return local.measure(512, opt, ["guard_both"], reverse)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    local.job.load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    local.job.dense.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = measure(args.opt, args.reverse, args.trace)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
