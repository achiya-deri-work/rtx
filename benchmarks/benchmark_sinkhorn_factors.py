"""Measure full and compact fixed-sequence transport on the same CUDA stream."""

import argparse
import csv
import math
import statistics
from pathlib import Path

import torch

from rtx._routing_sequence import _cacheable, _layout, _Transport
from rtx.routing import RoutingKernelConfig


def benchmark(n, e, k, length, steps):
    config = RoutingKernelConfig(
        qb_backend="native_warp_fused",
        qb_threads=256,
        metadata_backend="cute",
        packed_row_backend="warp",
        quota_cache_items=4,
        quota_threads=256,
        quota_early_exit=True,
    )
    token = tuple(config.to_token())
    assert _cacheable(_layout(n, length, e, k, steps, token), length)
    x = torch.randn(n, e, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    stream = torch.cuda.current_stream()
    graphs = {}
    outputs = {}
    volumes = {}
    for mode in ("full", "factors"):

        def forward(compact=mode == "factors"):
            return _Transport.apply(x, length, k, steps, token, compact)

        y, _ = forward()
        torch.autograd.grad(y, x, dy)
        fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd, stream=stream):
            y, p = forward()
        volumes[mode] = sum(v.nbytes for v in y.grad_fn.saved_tensors) / 2**20
        bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(bwd, stream=stream):
            (dx,) = torch.autograd.grad(y, x, dy)
        graphs[mode] = (fwd, bwd)
        outputs[mode] = (y, p, dx)

    for _ in range(4):
        with torch.no_grad():
            x.normal_()
            dy.normal_()
        for pair in graphs.values():
            for graph in pair:
                graph.replay()
        for a, b in zip(*outputs.values(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def time_calls(mode, phase):
        fwd, bwd = graphs[mode]
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        begin.record()
        for _ in range(20):
            if phase != "backward":
                fwd.replay()
            if phase != "forward":
                bwd.replay()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 50

    for phase in ("step", "forward", "backward"):
        for mode in graphs:
            time_calls(mode, phase)
        samples = {"full": [], "factors": []}
        for flag in "ABBABAABBAABABBA" * 4:
            mode = "full" if flag == "A" else "factors"
            samples[mode].append(time_calls(mode, phase))
        for mode, values in samples.items():
            yield {
                "tokens": n,
                "experts": e,
                "top_k": k,
                "length": length,
                "steps": steps,
                "phase": phase,
                "mode": mode,
                "saved_MiB": volumes[mode],
                "samples": len(values),
                "median_us": statistics.median(values),
                "p95_us": sorted(values)[math.ceil(len(values) * 0.95) - 1],
                "p99_us": max(values),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(641)
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = [
            r
            for n, e in [
                (12800, 100),
                (25600, 100),
                (38400, 100),
                (51200, 100),
                (8192, 32),
                (16384, 32),
                (32768, 32),
                (30720, 60),
                (32768, 128),
            ]
            for r in benchmark(n, e, 4, 512, 5)
        ]
    with args.out.open("w") as fo:
        writer = csv.DictWriter(fo, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
