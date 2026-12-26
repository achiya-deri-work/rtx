"""Compiled D512 at 4K, fresh packs, identical gradient schedules for all NV arms."""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_projection_supply as supply
from .probe_projection_registers import PanelPack, WarpProduct, launch

# Best geometry shared by both cards. Include both output vector sizes.
CASES = {
    "vec4": (4, False, 8, 0),
    "vec8": (2, True, 4, 0),
    "paired_scale": (2, True, 8, 2),
}


def schedule(name, inputs):
    unroll, wide, warps, group = CASES[name]
    pack = PanelPack(512, True, warps, True, wide, False, group)
    product = WarpProduct(2, 2, 16, unroll, True, 4, wide, group)
    calls = []

    def dispatch(p, cfg, a, b, qx, sx, qw, sw, f):
        assert (a.data_ptr(), b.data_ptr()) in inputs
        assert (p.m, p.n, p.k) == (4096, 512, 512)
        out = torch.empty_like(a)
        if torch.cuda.is_current_stream_capturing():
            calls.append((a.data_ptr(), b.data_ptr()))
        launch(pack, p.m, p.n, a, b, f, qx, sx, qw, sw)
        launch(product, p.m, p.n, qx, qw, sx, sw, out)
        return out

    return patch.object(supply.pipe, "run", dispatch), calls


def capture(name, op, x, w, dy, ready):
    inputs = [(x.data_ptr(), w.data_ptr())]
    scope, calls = schedule(name, inputs)
    with scope:
        graph = supply.capture(op, (x, w), dy)
    assert calls == inputs, calls
    return graph


def trace(arms, reverse):
    keys = list(arms)
    for key in keys:
        arms[key][0].replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for key in keys:
        for _ in range(64):
            arms[key][0].replay()
        torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    return {"order": [("4k_o", key) for key in keys]}


def depth_run(reverse, compare_control):
    from . import compare_projection_replay_depth as depth

    def capture_set(key, inputs, depths):
        from contextlib import nullcontext

        pointers = [(x.data_ptr(), w.data_ptr()) for x, w, _ in inputs]
        assert len(set(pointers)) == len(inputs)
        scope = nullcontext()
        if key == "mx":
            fn, _ = supply.plan("mx", 1, supply.MXFP8Problem(4096, 512, 512))
        else:
            fn = partial(
                supply.direct_projection,
                fwd=supply.Pipeline(stages=2, unroll=3, stripe=1 if reverse else 2).key,
                dx="coop_3",
                dw="64x64",
                parallel="dw_first",
                prepack=False,
            )
            if key == "early":
                scope, calls = schedule("paired_scale", pointers)
        torch.compiler.reset()
        with scope:
            result = depth.capture_set(fn, inputs, depths)
        if key == "early":
            assert calls == [ptr for n in depths for ptr in pointers[:n]]
        return result

    with patch.object(depth, "capture", capture_set):
        result = depth.run(reverse, compare_control=compare_control)
    result["mapping"] = {"serial": "fresh", "early": "paired_scale", "mx": "mx"}
    result["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--depth", action="store_true")
    p.add_argument("--compare-control", action="store_true")
    args = p.parse_args()
    if args.compare_control and not args.depth:
        p.error("Control pairing requires --depth")
    if args.depth and args.trace:
        p.error("Choose one measurement")
    if args.out.exists():
        raise FileExistsError(args.out)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(supply, "NAMES", ("fresh", *CASES)),
        patch.object(supply, "capture_supply", capture),
        patch.object(supply, "time_pairs", trace if args.trace else supply.time_pairs),
    ):
        results = (
            depth_run(args.reverse, args.compare_control)
            if args.depth
            else supply.run(args.reverse)
        )
    results["cases"] = CASES
    if args.trace:
        results["order"] = results.pop("pairs")["order"]
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
