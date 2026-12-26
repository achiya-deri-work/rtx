"""Inspect backward overlap separately from uninstrumented paired timing."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_direct_projection import direct_projection

from .compare_eden_forward_save import SHAPES
from .compare_eden_pack import validate
from .compare_situ_mx import capture


def trace(graph):
    f, b = graph[:2]
    f.replay()
    for _ in range(8):
        b.replay()
    torch.cuda.synchronize()
    count = 16
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(count):
            b.replay()
        torch.cuda.synchronize()
    events = sorted(
        [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA],
        key=lambda e: e.time_range.start,
    )
    assert events and len(events) % count == 0
    width = len(events) // count
    names = [e.name[:130] for e in events[:width]]
    print(names, flush=True)
    assert width >= 2
    intervals = []
    overlaps = []
    for i in range(0, len(events), width):
        group = events[i : i + width]
        assert sorted(e.name[:130] for e in group) == sorted(names)
        a, b = group[-2:]
        assert all("PingPongGemm" in e.name for e in (a, b))
        start = group[0].time_range.start
        intervals.append(
            [
                [
                    e.name[:130],
                    e.device_resource_id,
                    e.time_range.start - start,
                    e.time_range.end - start,
                ]
                for e in (a, b)
            ]
        )
        overlaps.append(
            max(0, min(a.time_range.end, b.time_range.end) - b.time_range.start)
        )
    return {
        "kernels": names,
        "pairs": intervals,
        "median_overlap_us": median(overlaps),
        "min_overlap_us": min(overlaps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (4, 0, 1):
            m, d, n = SHAPES[i]
            torch.manual_seed(731)
            x, w, y = [
                torch.randn(*s, device="cuda").mul_(a).bfloat16()
                for s, a in [((m, d), 1.0), ((n, d), 0.02), ((m, n), 0.01)]
            ]
            x.requires_grad_()
            w.requires_grad_()
            graphs = {}
            for order in ("serial", "dw_first"):
                fn = partial(direct_projection, dw="64x64", parallel=order)
                g = capture(fn, (x, w), y)
                if graphs:
                    validate(graphs["serial"], g, x, w, y)
                graphs[order] = g
                result = trace(g)
                print(i, order, result["median_overlap_us"], flush=True)
                results.append(dict(shape=SHAPES[i], parallel=order, **result))
                args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
