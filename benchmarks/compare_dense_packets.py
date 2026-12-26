"""Screen four-word Philox packets in matched 8K bidirectional SiTU updates."""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, cute

from rtx import experimental_dense_inductor as rounding
from rtx.kernels import situ_e32
from rtx.kernels.nvfp4_rng import philox4x32

from . import compare_dense_evict as job


class Packet(situ_e32.Seeded):
    """Reserve the old counter interval. Use all lanes of every fourth packet."""

    @cute.jit
    def scale_draws(self, seed, i):
        draws = cute.make_rmem_tensor(4, Float32)
        words = philox4x32(seed, self.offset + i, 0)
        for j in cutlass.range_constexpr(4):
            bits = words[j].bitcast(Int32)
            draws[j] = (bits ^ (bits >> 31)).to(Float32) * Float32(4.6566127342e-10)
        return draws


def measure(opt, keys, reverse=False):
    interleave = job.timing.interleave
    build = job.dense.build
    original = situ_e32.Seeded
    plans = {}

    def compare(_, order, create, validate):
        def make(name):
            if name == "mx":
                return create(name)
            packet = name in ("packet", "combined")
            split = name in ("split", "combined")

            def model(cfg, precision):
                nv = cfg.plans["situ"]["nv"]
                nv.update(gate_path="pairs", adjoint_path="paired_corrected")
                if split:
                    nv["down_dw_tile"] = "128x128_split4"
                plans[name] = {"packet": packet, "split": split, "situ": nv}
                return build(cfg, precision)

            with (
                patch.object(job.dense, "build", model),
                patch.object(situ_e32, "Seeded", Packet if packet else original),
                patch.object(
                    rounding,
                    "DenseScaleRounding",
                    partial(rounding.DenseScaleRounding, projection_zero_safe=True),
                ),
            ):
                return create("x4")

        def check(arms):
            out = validate({"mx": arms["mx"], "both": arms["guard"]})
            out["guard"] = out.pop("both")
            for key in keys:
                arm = arms[key]
                job.dense.verify(arm, opt)
                assert torch.equal(arm.rng, arms["guard"].rng)
                assert arm.history[0][:2] == arms["guard"].history[0][:2]
                out[key] = arm.check(arm.ids[524:])
                assert torch.isfinite(torch.tensor(out[key])).all()
                if arm.cursor == 524:
                    assert all(torch.isfinite(t).all() for t in arm.opt.state())
            return out

        return interleave(["mx", "guard", *keys], order, make, check)

    with patch.object(job.timing, "interleave", compare):
        result = job.run(512, opt, packs=("x4",), reverse=reverse)
    result["plans"] = plans
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument("arms", nargs="+", choices=("packet", "split", "combined"))
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists() or len(set(args.arms)) != len(args.arms):
        p.error("Expected unique arms and a new output file")
    job.load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    job.dense.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = measure(args.opt, args.arms, args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
