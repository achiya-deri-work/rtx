"""Time five rounds of flat E128 quota initialization before the repair loop.

Put the gpu-benchmarking skill scripts directory on PYTHONPATH for paired_bench.
"""

import argparse
import json
from pathlib import Path

import torch

from rtx._routing_hard import _compile_body, _initialize_native


def capture(x, backend):
    def initialize(scores):
        return _initialize_native(scores, 4, 5, backend, 128)

    compiled = _compile_body(initialize, [x])
    for _ in range(3):
        compiled(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = compiled(x)
    return graph, output


def run(rows):
    from paired_bench import measure

    torch.manual_seed(711)
    x = torch.rand(rows, 128, device="cuda")
    a, baseline = capture(x, "native_warp")
    b, candidate = capture(x, "native_warp_wide")
    for _ in range(3):
        x.uniform_()
        a.replay()
        b.replay()
        assert all(torch.equal(u, v) for u, v in zip(baseline, candidate, strict=True))
    return measure(
        a.replay,
        b.replay,
        repeats=12,
        metadata={
            "rows": rows,
            "experts": 128,
            "k": 4,
            "seed": 711,
            "iterations": 5,
            "control": "native_warp",
            "candidate": "native_warp_wide",
            "device": str(torch.cuda.get_device_properties(0).uuid),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        results = {}
        for rows in (16384, 32768):
            results[rows] = run(rows)
            print(rows, results[rows]["summary"], flush=True)
    with args.out.open("x") as f:
        json.dump(results, f, allow_nan=False)
        f.write("\n")
