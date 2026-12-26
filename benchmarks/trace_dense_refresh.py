"""Capture the 12 updates after warmup and require the measured history."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import compare_dense_refresh as experiment


def trace(opt, folder):
    archive = json.loads((folder / f"stack{opt}.json").read_bytes())

    def measure(keys, reverse, create, validate):
        arms = {k: create(k + "_tuned") for k in ("mx", "nv")}
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for k, arm in arms.items():
            with torch.cuda.nvtx.range("dense_" + k):
                arm.advance(12)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        for k, arm in arms.items():
            assert arm.history == archive["history"][k + "_tuned"][:24]
            print("verified", k, arm.cursor)
        return {}

    with patch.object(experiment.timing, "interleave", measure):
        experiment.run(opt, folder / "plans.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    experiment.dense.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        trace(a.opt, a.folder)
