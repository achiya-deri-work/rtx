"""Replay the registered fixed 7,168-warp producer against NVFP4 and MXFP8."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch

from rtx.configs.projection_pipeline import FRONT_PACK, WARP_OUT

from . import compare_projection_warp_out as registered

depth = registered.depth


def capture(key, inputs, depths):
    if key == "mx":
        return registered.capture(key, inputs, depths)
    with patch.object(
        registered, "WARP_OUT", FRONT_PACK if key == "early" else WARP_OUT
    ):
        return registered.capture("early", inputs, depths)


def run(out, reverse):
    with patch.object(depth, "capture", capture):
        result = depth.run(reverse, compare_control=True)
    tuned = registered.search(out.with_suffix(".tuning"), 4096, 12)
    assert FRONT_PACK.key in {r["fwd"] for r in tuned["trials"]}
    files = [
        __file__,
        registered.__file__,
        depth.__file__,
        "rtx/kernels/projection_warp.py",
        "rtx/kernels/projection_pipeline.py",
        "rtx/configs/projection_pipeline.py",
        "rtx/autotune/eden_projection.py",
        "rtx/autotune/projection_pipeline.py",
        "rtx/kernels/pingpong.py",
        "rtx/experimental_direct_projection.py",
    ]
    return dict(
        result,
        search=tuned,
        base=WARP_OUT.key,
        tested=FRONT_PACK.key,
        grad=registered.CONFIG,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        cutlass=cutlass.__version__,
        source={p.name: sha256(p.read_bytes()).hexdigest() for p in map(Path, files)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists() or a.out.with_suffix(".tuning").exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.out, a.reverse)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
