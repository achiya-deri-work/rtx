"""Isolate the launch dependency between the native packer and warp-local GEMM."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch

from rtx.kernels import projection_pipeline as pipeline

from . import compare_projection_warp_out as registered

depth = registered.depth


class SerialPack(pipeline.NativePack):
    trigger = False


def capture(key, inputs, depths):
    if key == "mx":
        return registered.capture(key, inputs, depths)
    if key == "serial":
        # The replay harness names its incumbent "serial". Here the
        # incumbent is the registered PDL schedule, including the trigger.
        return registered.capture("early", inputs, depths)

    calls = 0
    original = pipeline.compile_product

    def compile_serial(p, plan, device):
        nonlocal calls
        assert plan == registered.WARP_OUT
        calls += 1
        return original(p, replace(plan, pdl=0), device)

    with (
        patch.object(pipeline, "NativePack", SerialPack),
        patch.object(pipeline, "compile_product", compile_serial),
    ):
        result = registered.capture("early", inputs, depths)
    assert calls >= sum(depths)
    return result


def run(reverse):
    with patch.object(depth, "capture", capture):
        report = depth.run(reverse, compare_control=True)
    files = [
        __file__,
        registered.__file__,
        depth.__file__,
        pipeline.__file__,
        "rtx/kernels/projection_warp.py",
        "rtx/kernels/eden_projection.py",
        "rtx/kernels/pingpong.py",
        "rtx/experimental_direct_projection.py",
    ]
    return dict(
        report,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        cutlass=cutlass.__version__,
        base=registered.WARP_OUT.key,
        tested=replace(registered.WARP_OUT, pdl=0).key,
        grad=registered.CONFIG,
        source={
            str(p.relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
            for p in (Path(file).resolve() for file in files)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
