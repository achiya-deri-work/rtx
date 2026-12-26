"""Run the same live E128 comparison with the optional fused dX epilogue."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_live_loop as pair
from . import report_situ_live_loop as report
from . import situ_shared_dx as dx

ROOT = pair.ROOT / "shared_dx"


def signatures():
    return {
        str(p): pair.signature(p)
        for p in (
            ROOT / "protocol.md",
            Path(dx.__file__).relative_to(Path.cwd()),
            Path(__file__).relative_to(Path.cwd()),
            Path("rtx/kernels/mxfp8_moe_token_reduce.py"),
            Path("rtx/experimental_situ_moe.py"),
        )
    }


def run(opt, path, vector, lanes):
    if path.exists():
        raise FileExistsError(path)
    prior = pair.control.study.load(pair.ROOT / f"{opt}.json")
    report.audit(prior, opt)
    with patch.object(
        pair.live.study.inline,
        "TrainingSeeds",
        partial(dx.Fused, vector=vector, lanes=lanes),
    ):
        record = pair.run(opt)
    report.audit(record, opt)
    assert record["counts"]["shared_dx"] == 4
    assert record["history"] == prior["history"]
    for now, old in zip(record["rows"], prior["rows"], strict=True):
        for field in ("off", "tracked"):
            assert now[field]["score"] == old[field]["score"]
    record.update(fusion=signatures(), vector=vector, lanes=lanes)
    pair.control.write(path, record)
    for field in ("gpu_ms", "wall_ms"):
        print(report.by_clock(record, field), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=("adamw", "muon"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--vector", type=int, default=4)
    parser.add_argument("--lanes", type=int, default=32)
    a = parser.parse_args()
    pair.control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.opt, a.out, a.vector, a.lanes)
