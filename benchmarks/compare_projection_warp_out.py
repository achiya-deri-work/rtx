"""Time the registered warp store via direct_projection and fullgraph autograd."""

import argparse
import json
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch

from rtx.configs.projection_pipeline import WARP_OUT, Pipeline
from rtx.experimental_direct_projection import direct_projection

from . import compare_projection_replay_depth as depth
from .tune_projection_pipeline import MXFP8Problem, plan, search

CONTROL = replace(Pipeline(), stages=2, unroll=3, stripe=2)
CONFIG = {"dx": "coop_3", "dw": "64x64", "parallel": "dw_first", "prepack": False}


def capture(key, inputs, depths):
    torch.compiler.reset()
    if key == "mx":
        fn, _ = plan("mx", 1, MXFP8Problem(4096, 512, 512))
    else:
        fn = partial(
            direct_projection,
            fwd=(WARP_OUT if key == "early" else CONTROL).key,
            **CONFIG,
        )
    return depth.capture_set(fn, inputs, depths)


def run(out, reverse, previous):
    if previous:
        earlier = json.loads(previous.read_bytes())
        assert earlier["device"] == str(torch.cuda.get_device_properties(0).uuid)
        tuned = earlier["search"]
    else:
        tuned = search(out.with_suffix(".tuning"), 4096, 12)
    with patch.object(depth, "capture", capture):
        report = depth.run(reverse)
    files = [
        __file__,
        depth.__file__,
        "rtx/configs/projection_pipeline.py",
        "rtx/kernels/projection_pipeline.py",
        "rtx/kernels/pingpong.py",
        "rtx/kernels/projection_warp.py",
        "rtx/experimental_direct_projection.py",
        "rtx/autotune/eden_projection.py",
    ]
    return dict(
        report,
        search=tuned,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        cutlass=cutlass.__version__,
        base=CONTROL.key,
        tested=WARP_OUT.key,
        grad=CONFIG,
        source={
            str(p.relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
            for p in (Path(file).resolve() for file in files)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(args.out, args.reverse, args.previous)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
