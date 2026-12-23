"""Compiled dense backward profiling with a fresh forward for each replay."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_ms_eden_mlp import forward_config
from rtx.experimental_situ_eden import SiTUSchedule, situ_eden
from rtx.fp4_mlp import nvfp4_mlp

from .compare_situ_backward import capture

SHAPES = [(8192, 768, 1536), (2048, 768, 256), (8192, 1024, 2560), (4096, 512, 1280)]


def setup(shape, arm, opts):
    m, k, h = shape
    torch.manual_seed(713)

    def rand(*dims, std=1.0):
        return (torch.randn(dims, device="cuda") * std).bfloat16()

    args = [
        t.requires_grad_()
        for t in (rand(m, k), rand(2 * h, k, std=0.02), rand(k, h, std=0.02))
    ]
    dy = rand(m, k, std=0.01)
    cfg = forward_config(h, four_over_six=True)
    plan = SiTUSchedule(**opts)
    if arm == "mx":

        def fn(*a):
            return nvfp4_mlp(*a, config=cfg)
    else:

        def fn(*a):
            return situ_eden(*a, schedule=plan)

    pre_capture = torch.cuda.memory_allocated()
    f, b, y, g = capture(fn, args, dy)
    capture_delta = torch.cuda.memory_allocated() - pre_capture
    for _ in range(16):
        f.replay()
        b.replay()
    torch.cuda.synchronize()
    assert all(torch.isfinite(t).all() for t in (y, *g))
    ref = tuple(t.clone() for t in g)
    torch.cuda.reset_peak_memory_stats()
    start_alloc = torch.cuda.memory_allocated()
    events = [
        [torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(50)
    ]
    for start, mid, end in events:
        start.record()
        f.replay()
        mid.record()
        b.replay()
        end.record()
    torch.cuda.synchronize()
    times = [[s.elapsed_time(m) * 1000, m.elapsed_time(e) * 1000] for s, m, e in events]
    growth = torch.cuda.memory_allocated() - start_alloc
    peak = torch.cuda.max_memory_allocated() - start_alloc
    cos = [
        float(
            torch.nn.functional.cosine_similarity(
                a.float().flatten(), b0.float().flatten(), 0
            )
        )
        for a, b0 in zip(g, ref, strict=True)
    ]
    assert min(cos) > 0.9
    meta = {
        "shape": shape,
        "capture_delta": capture_delta,
        "replay_start_allocated": start_alloc,
        "arm": arm,
        "plan": opts if arm != "mx" else None,
        "times_us": times,
        "cos": cos,
        "live_delta": growth,
        "peak_delta": peak,
    }
    print(shape, arm, median(t[1] for t in times), flush=True)
    return (f, b, y, g, args, dy), meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--mode", choices=("timeline", "counters", "events"), default="events"
    )
    p.add_argument(
        "--shapes", type=int, choices=range(len(SHAPES)), nargs="+", default=range(4)
    )
    p.add_argument("--arms", choices=("eden", "mx"), nargs="+", default=["eden", "mx"])
    policy = p.add_mutually_exclusive_group()
    policy.add_argument("--schedule", type=json.loads, default={})
    policy.add_argument(
        "--plans",
        type=Path,
        help="Saved SiTU shape/config list. Replay the exact schedules.",
    )

    args = p.parse_args()
    plans = {}
    if args.plans:
        for row in json.loads(args.plans.read_text()):
            shape = tuple(row["shape"])
            if shape in plans:
                p.error(f"Duplicate schedule for {shape}")
            plans[shape] = row["config"]
        for i in args.shapes:
            if SHAPES[i] not in plans:
                p.error(f"Missing schedule for {SHAPES[i]}")
    with torch.cuda.stream(torch.cuda.Stream()):
        graphs = []
        meta = []
        for i in args.shapes:
            for arm in args.arms:
                torch.compiler.reset()
                opts = (
                    plans[SHAPES[i]]
                    if args.plans
                    else {"xor_exchange": i != 2, **args.schedule}
                )
                captured, info = setup(SHAPES[i], arm, opts)
                graphs.append(captured)
                meta.append(info)
        if args.mode != "events":
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for f, b, *_ in graphs:
                for _ in range(12 if args.mode == "timeline" else 1):
                    f.replay()
                    b.replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            for (_, _, y, g, *_), info in zip(graphs, meta, strict=True):
                assert all(torch.isfinite(t).all() for t in (y, *g))
        args.output.write_text(json.dumps(meta, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
