"""Capture twelve verified 8K updates using the one-grid dense SiTU schedule."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_dense_evict as job


def trace_guards(opt, *, overlap=False):
    from . import compare_situ_local

    def measure(keys, reverse, create, validate):
        if overlap:
            from .confirm_dense_pack import plan_bytes

            build = job.dense.build
            plan = json.loads(plan_bytes(512, opt, overlap=True))["situ"]["nv"]

            def make(tag):
                def model(cfg, precision):
                    cfg.plans["situ"]["nv"].update(plan)
                    if tag == "serial":
                        cfg.plans["situ"]["nv"].update(down_parallel="", gu_parallel="")
                    return build(cfg, precision)

                with patch.object(job.dense, "build", model):
                    return create("guard_both")

            arms = {k: make(k) for k in ("serial", "overlap")}
        else:
            arms = {k: create(k) for k in ("pairs", "guard_both")}
        assert all(a.cursor == 12 for a in arms.values())
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for k, arm in arms.items():
            with torch.cuda.nvtx.range("guards_" + k):
                arm.advance(12)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert all(a.cursor == 24 for a in arms.values())
        return {
            "scores": validate({**arms, "x4": next(iter(arms.values()))}),
            "plans": {k: vars(a.model.layers[0].mlp.plan) for k, a in arms.items()},
            "history": {k: a.history for k, a in arms.items()},
        }

    with patch.object(job.timing, "interleave", measure):
        return compare_situ_local.measure(512, opt, ["pairs", "guard_both"])


def trace(width):
    def measure(keys, reverse, create, validate):
        arm = create("x4")
        assert arm.cursor == 12
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range("dense_x4"):
            arm.advance(12)
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert arm.cursor == 24
        return {
            "last": arm.history[-1],
            "score": validate({"both": arm}),
            "plan": vars(arm.model.layers[0].mlp.plan),
        }

    with patch.object(job.timing, "interleave", measure):
        return job.run(width, "adamw" if width == 512 else "muon", packs=("x4",))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(512, 1024))
    p.add_argument("out", type=Path)
    p.add_argument("--guards", choices=("muon", "adamw"))
    p.add_argument("--overlap", action="store_true")
    args = p.parse_args()
    if args.overlap and not args.guards:
        p.error("Use --guards with --overlap")
    if args.guards and args.width != 512:
        p.error("Guard traces use the D512 archive")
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
        info = (
            trace_guards(args.guards, overlap=args.overlap)
            if args.guards
            else trace(args.width)
        )
    with args.out.open("x") as f:
        json.dump(info, f, allow_nan=False)
