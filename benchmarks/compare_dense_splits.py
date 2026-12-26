"""Screen D512 projection and SiTU dW splits on 524 matched complete updates."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_dense_evict as job


def measure(opt, reverse):
    interleave = job.timing.interleave
    build = job.dense.build
    schedules = {}

    def compare(keys, order, create, validate):
        def make(key):
            if key == "mx":
                return create("mx")

            def model(cfg, precision):
                nv = cfg.plans["situ"]["nv"]
                nv["gate_path"] = "pairs"
                if key in ("both", "situ"):
                    nv["down_dw_tile"] = "128x128_split4"
                if key in ("both", "proj"):
                    cfg.plans["out"]["nv"]["dw"] = "64x128_split4"
                    cfg.plans["qkv"]["nv"]["dw"] = "128x128_split4"
                schedules[key] = {
                    role: cfg.plans[role]["nv"] for role in ("out", "qkv", "situ")
                }
                return build(cfg, precision)

            with patch.object(job.dense, "build", model):
                return create("x4")

        def check(arms):
            out = validate({"mx": arms["mx"], "both": arms["pairs"]})
            out["pairs"] = out.pop("both")
            for k in ("proj", "situ", "both"):
                arm = arms[k]
                job.dense.verify(arm, opt)
                assert torch.equal(arm.rng, arms["pairs"].rng)
                assert arm.history[0][:2] == arms["pairs"].history[0][:2]
                out[k] = arm.check(arm.ids[12 + 16 * job.timing.REPEATS :])
                assert torch.isfinite(torch.tensor(out[k])).all()
                if arm.cursor == 524:
                    assert all(torch.isfinite(t).all() for t in arm.opt.state())
            return out

        return interleave(["mx", "pairs", "proj", "situ", "both"], order, make, check)

    with patch.object(job.timing, "interleave", compare):
        result = job.run(512, opt, packs=("x4",), reverse=reverse)
    result["plans"] = schedules
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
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
        result = measure(args.opt, args.reverse)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
