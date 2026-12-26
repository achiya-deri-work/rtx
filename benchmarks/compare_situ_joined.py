"""Compare dense or routed RHT16 schedules to the prior plan and full MXFP8."""

import argparse
import json
import time
from pathlib import Path

import torch

from .compare_situ_mx import (
    candidate,
    capture,
    cases,
    inputs,
    measure,
    oracle,
    screen,
    speed,
)


def replay(graph):
    graph[0].replay()
    graph[1].replay()


def run(idx, row, direct, wide=False):
    shape, plan = cases("dense")[idx]
    paired = plan | {"adjoint_path": "paired", "joint_dy": True}
    joined = paired | {
        "adjoint_path": "paired_join",
        "joint_peaks": True,
        "pack_scales": True,
        "z_tile": "32x16",
        "gu_tile": "32x16",
        "x_tile": "32x16",
        "down_tile": "16x16",
    }
    if wide:
        paired = joined
        joined = joined | {"adjoint_path": "paired_wide"}
    return compare(idx, row, direct, "dense", shape, plan, paired, joined)


def experts(idx, row, direct, weights_first):
    shape, plan = cases("moe")[idx]
    if shape[-1] != 128:
        raise ValueError("Expert schedule comparisons require H128")
    old = row["trials"]["nv"][row["selected"]["nv"]]["config"]
    paired = old | {
        "scatter_input": True,
        "down_panel": {1: 384, 2: 256, 3: 384, 4: 256, 6: 512, 7: 128}.get(idx, 0),
        "adjoint": "paired",
        "packed_gather": True,
    }
    if weights_first:
        paired.update(adjoint=old["adjoint"], packed_gather=old["packed_gather"])
    return compare(
        idx,
        row,
        direct,
        "moe",
        shape,
        plan,
        paired,
        paired
        | ({"weights_first": True} if weights_first else {"adjoint": "paired_wide"}),
    )


def compare(idx, row, direct, kind, shape, plan, paired, joined):
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    result = {
        "shape": shape,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "rotation_size": 16,
        "arms": {},
    }
    for label, options in (("mx", plan), ("paired", paired), ("nv", joined)):
        arm = "mx" if label == "mx" else "nv"
        fn, config = candidate(
            kind,
            arm,
            options,
            0 if kind == "moe" and arm == "nv" else row["selected"][arm],
            ids,
            inv,
            rotation_size=16,
        )
        t = time.monotonic()
        g = graphs[label] = capture(fn, args, dy)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - t
        ms, scores = screen(g, ref)
        result["arms"][label] = {
            "config": config,
            "warm_capture_s": elapsed,
            "screen_ms": ms,
            "cosine_rel_l2": scores,
        }
        print(shape, label, ms, flush=True)
    for seed in (700, 701):
        with torch.no_grad():
            args[0].normal_()
            dy.normal_(std=0.01)
        for label in ("paired", "nv"):
            torch.manual_seed(seed)
            replay(graphs[label])
            if label == "paired":
                state = torch.cuda.get_rng_state()
            elif not torch.equal(state, torch.cuda.get_rng_state()):
                raise ValueError("Different RNG advance")
        a, b = graphs["paired"], graphs["nv"]
        for u, v in zip((a[2], *a[3]), (b[2], *b[3]), strict=True):
            torch.testing.assert_close(u, v, rtol=0, atol=0)
    result["exact_replay_seeds"] = [700, 701]
    if direct:
        from paired_bench import measure as paired_measure

        key = "adjoint_path" if kind == "dense" else "adjoint"
        order = joined.get("weights_first", False)
        result["incumbent_pair"] = paired_measure(
            lambda: replay(graphs["paired"]),
            lambda: replay(graphs["nv"]),
            metadata={
                "shape": shape,
                "command": "python -m benchmarks.compare_situ_joined --direct"
                + (
                    " --weights-first"
                    if order
                    else " --experts"
                    if kind == "moe"
                    else " --wide"
                    if joined[key] == "paired_wide"
                    else ""
                ),
                "case": idx,
                "A": "input first" if order else paired[key],
                "B": "weights first" if order else joined[key],
                "phase": "training",
            },
            gap=4,
            repeats=12,
        )
        if order:
            result["forward_pair"] = paired_measure(
                graphs["paired"][0].replay,
                graphs["nv"][0].replay,
                metadata={
                    "shape": shape,
                    "case": idx,
                    "command": "python -m benchmarks.compare_situ_joined --weights-first --direct",
                    "phase": "forward",
                    "A": "input first",
                    "B": "weights first",
                },
                gap=4,
                repeats=24,
            )
    timed = measure(graphs, ("mx", "nv"), 12)
    ratios, gain = speed(timed["groups"])
    print("speed", shape, gain, flush=True)
    return {**result, **timed, "ratios": ratios, "speedup": gain}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument(
        "--direct",
        action="store_true",
        help="Also compare the old joint path with paired_bench on PYTHONPATH",
    )
    variants = p.add_mutually_exclusive_group()
    variants.add_argument(
        "--wide", action="store_true", help="Compare 256-bit loads to paired_join"
    )
    variants.add_argument(
        "--experts",
        action="store_true",
        help="Compare paired_wide and paired on routed H128",
    )
    variants.add_argument(
        "--weights-first",
        action="store_true",
        help="Compare packing before and after scatter on routed H128",
    )
    a = p.parse_args()
    if a.weights_first:
        a.experts = True
    kind = "moe" if a.experts else "dense"
    data = json.loads(Path(f"docs/nvfp4_goal/{kind}.json").read_text())
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            torch.compiler.reset()
            shape, _ = cases(kind)[idx]
            row = next(r for r in data["rows"] if tuple(r["shape"]) == shape)
            rows.append(
                experts(idx, row, a.direct, a.weights_first)
                if a.experts
                else run(idx, row, a.direct, a.wide)
            )
            a.output.write_text(json.dumps(rows, allow_nan=False, indent=1) + "\n")
