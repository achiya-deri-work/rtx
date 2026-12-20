"""Compiled, fixed-shape QKV linear training at the sparse encoder boundary."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import rtx
from benchmarks.profile_sparse_moe import compiled, measure
from benchmarks.train_sparse_mlm import qkv_options


def capture(mode, x, w, dy, cache):
    timing = "cuda_graph" if mode == "graph" else "host"
    options = (
        {
            "autotune": "balanced",
            "tuning_policy": rtx.AutotunePolicy.preset(
                "quick",
                forward_measurement_mode=timing,
                backward_measurement_mode=timing,
            ),
            "autotune_cache_dir": str(cache),
        }
        if mode in ("quick", "graph")
        else dict(autotune="off", **qkv_options(mode))
    )

    def linear(x, w):
        if mode == "bf16":
            return F.linear(x, w)
        return rtx.mxfp8_linear(x, w, **options)

    fn = compiled(linear)

    def step():
        y = fn(x, w)
        return (y, *torch.autograd.grad(y, (x, w), dy))

    for _ in range(4):
        ref = step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        results = step()
    graph.replay()
    torch.testing.assert_close(results, ref, rtol=0, atol=0)
    return graph, results, fn


def run(args):
    torch.manual_seed(841)
    m, n, k = args.tokens, args.output_width, args.width
    x, w = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
        for shape in ((m, k), (n, k))
    )
    dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    controls = ("quick",) if args.quick_cache else ("bf16", "mxfp8")
    candidate = "graph" if args.compare_timing else "vector"
    if args.compare_timing and not args.quick_cache:
        raise ValueError("--compare-timing requires --quick-cache")
    variants = {
        key: capture(key, x, w, dy, args.quick_cache) for key in (*controls, candidate)
    }
    record = {}
    for name in controls:
        control = variants[name]
        best = variants[candidate]
        diffs = []
        for a, b in zip(control[1], best[1], strict=True):
            diffs.append(
                float(
                    (a.detach().float() - b.detach().float()).norm()
                    / a.detach().float().norm()
                )
            )
        result = measure(
            control[0].replay,
            best[0].replay,
            metadata={
                "control": name,
                "candidate": candidate,
                "mnk": [m, n, k],
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "rel_l2_y_dx_dw": diffs,
                "repeats": args.repeats,
            },
            repeats=args.repeats,
        )
        print(name, result["summary"], diffs, flush=True)
        record[name] = result
    args.output.write_text(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--quick-cache", type=Path, help="Compare only against the quick autotuner"
    )
    parser.add_argument(
        "--compare-timing",
        action="store_true",
        help="Compare quick host and graph tuning with identical trial caps",
    )
    parser.add_argument("--tokens", type=int, default=7680)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--output-width", type=int, default=2304)
    parser.add_argument("--repeats", type=int, default=96)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
