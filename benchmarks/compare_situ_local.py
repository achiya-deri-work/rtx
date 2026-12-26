"""Test SiTU schedules in complete bidirectional updates with archived state checks."""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_dense_evict as job
from . import probe_situ_local as probe


def measure(d, opt, schedules, reverse=False):
    interleave = job.timing.interleave

    def compare(keys, order, create, validate):
        def make(key):
            if key in ("mx", "x4"):
                return create(key)
            if key.startswith("save"):
                from .probe_situ_save_pairs import selected

                with selected(16, 3, 4, int(key[4:])):
                    return create("x4")
            if key in (
                "paired_half",
                "pairs",
                "combined",
                "corrected_pairs",
                "guard_proj",
                "guard_both",
            ):
                from rtx import experimental_dense_inductor as rewrite

                corrected = key in ("corrected_pairs", "guard_both")
                guard_proj = key in ("guard_proj", "guard_both")
                build = job.dense.build

                def model(cfg, precision):
                    plan = cfg.plans["situ"]["nv"]
                    if corrected:
                        plan["adjoint_path"] = "paired_corrected"
                    elif key not in ("pairs", "guard_proj"):
                        plan["adjoint_path"] = "paired_half"
                    if key != "paired_half":
                        plan["gate_path"] = "pairs"
                    return build(cfg, precision)

                with (
                    patch.object(job.dense, "build", model),
                    patch.object(
                        rewrite,
                        "DenseScaleRounding",
                        partial(
                            rewrite.DenseScaleRounding, projection_zero_safe=guard_proj
                        ),
                    ),
                ):
                    arm = create("x4")
                for layer in arm.model.layers:
                    assert (layer.mlp.plan.gate_path == "pairs") == (
                        key != "paired_half"
                    )
                    assert (layer.mlp.plan.adjoint_path == "paired_half") == (
                        key in ("paired_half", "combined")
                    )
                    assert (
                        layer.mlp.plan.adjoint_path == "paired_corrected"
                    ) == corrected
                return arm
            calls = []

            def run(*args, **kwargs):
                if args[6] != probe.mode:
                    return probe.original(*args, **kwargs)
                assert args[9:13] == (1, 16, False, True) and not kwargs.get("e32")
                calls.append(tuple(args[0].shape))
                return probe.product(key, *args[:6])

            with patch.object(probe.eden, "_run_product", run):
                arm = create("x4")
            assert calls and set(calls) == {(8192, d // 2)}, calls
            return arm

        def check(arms):
            results = validate({**arms, "both": arms["x4"]})
            results.pop("both")
            return results

        return interleave(["mx", "x4", *schedules], order, make, check)

    with patch.object(job.timing, "interleave", compare):
        return job.run(d, opt, packs=("x4",), reverse=reverse)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d", type=int, choices=(512, 1024))
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("file", type=Path)
    p.add_argument("schedules", nargs="+")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.file.exists():
        raise FileExistsError(args.file)
    job.load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    job.dense.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = measure(args.d, args.opt, args.schedules, args.reverse)
    with args.file.open("x") as f:
        json.dump(result, f, allow_nan=False)
