"""One-command SM120 forward comparison. Run python -m benchmarks.bench_attention."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.bench_rtx_fa4 import Case, backend_api, input_data

ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def workloads(suite):
    """Sample shapes rather than a full Cartesian product."""
    def add(name, lengths, causal, d=64, h=8, g=8):
        return name, Case(len(set(lengths)) > 1, lengths, lengths, h, g, d, causal, None)

    cases = [
        add("encoder-512", (512,) * 4, False),
        add("encoder-2k", (2048,) * 4, False),
        add("images-16", (201, 401, 581, 1029, 1605, 2309, 789, 1301) * 2, False),
        add("decoder-2k", (2048,) * 2, True),
        add("gqa-2k", (2048,), True, 64, 32, 4),
        add("ragged-gqa128", (123, 513, 1511, 2048) * 2, True, 128, 8, 2),
    ]
    if suite == "broad":
        cases += [
            add("encoder-256", (256,) * 16, False),
            add("encoder-1k", (1024,) * 8, False),
            add("encoder-4k", (4096,) * 2, False),
            add("encoder-8k", (8192,), False),
            add("dino-512px", (1029,) * 8, False, 64, 6, 6),
            add("dino-1024px", (4101,) * 2, False, 64, 6, 6),
            add("encoder128-1k", (1024,) * 4, False, 128),
            add("encoder128-4k", (4096,) * 2, False, 128),
            add("ragged-mha128", (241, 531, 1031, 1997) * 2, False, 128),
            add("encoder-gqa128", (2048,) * 4, False, 128, 8, 2),
            add("decoder-512", (512,) * 8, True),
            add("decoder-4k", (4096,) * 2, True),
            add("decoder128-1k", (1024,) * 8, True, 128),
            add("decoder128-4k", (4096,) * 2, True, 128),
            add("gqa-512", (512,), True, 64, 32, 4),
            add("gqa-8k", (8192,), True, 64, 8, 2),
            add("ragged-decoder", (128, 512, 1024, 2048) * 4, True),
            add("ragged-gqa64", (129, 577, 1237, 2149) * 4, True, 64, 8, 2),
        ]
    return cases


def elapsed(graph, reps):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / reps


def paired_round(a, b, order, reps):
    for graph in (a, b, b, a):
        graph.replay()
    times = [elapsed(a if c == "A" else b, reps) for c in order]
    left, right = (statistics.median(t for c, t in zip(order, times) if c == side) for side in "AB")
    return dict(order=order, samples_ms=times, fa_ms=left, mx_ms=right, speedup=left / right)


def aggregate(rounds):
    return dict(rounds=rounds,
                **{key: statistics.median(r[key] for r in rounds) for key in ("fa_ms", "mx_ms", "speedup")})


def capture(fn, inputs, kwargs):
    for _ in range(3):
        eager = fn(*inputs, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn(*inputs, **kwargs)
    graph.replay()
    torch.testing.assert_close(out, eager, atol=0, rtol=0)
    if not torch.isfinite(out).all():
        raise RuntimeError("nonfinite attention")
    return graph, out


@torch.no_grad()
def run(args):
    import triton
    import rtx
    backends = ["fa2", "rtx"] + (["fa4"] if args.fa4_source else [])
    calls, provenance = {}, {}
    for name in backends:
        calls[name], info = backend_api(name, args)
        provenance[name] = {k: v for k, v in info.items() if k != "module"}
    def mx(*inputs, **kw):
        return rtx.flash_attention(*inputs, inference_precision="mxfp8", **kw)
    calls["mx"] = mx
    rows = []
    graphs = {}
    for i, (name, case) in enumerate(workloads(args.suite)):
        inputs, _, kw = input_data(case, args.seed + i)
        # The helper also supports training. The graphs below are forward only.
        inputs = tuple(x.detach() for x in inputs)
        variants = {key: capture(fn, inputs, kw) for key, fn in calls.items()}
        ref = variants["fa2"][1].float()
        delta = variants["mx"][1].float() - ref
        rel = (delta.norm() / ref.norm().clamp_min(1.e-10)).item()
        if not math.isfinite(rel) or rel > .10:
            raise RuntimeError(f"{name} MXFP8 relative L2 error {rel:.5f}")
        graphs[name] = inputs, kw, variants
        rows.append(dict(name=name, case=asdict(case), relative_l2=rel, max_abs=delta.abs().max().item(),
                         pairs={key: [] for key in backends}))
        print(f"Checked {name}   relative L2 {rel:.4f}", flush=True)
    for block, order in enumerate(ORDERS):
        if block:
            time.sleep(4)
        for row in rows:
            variants = graphs[row["name"]][2]
            for key, samples in row["pairs"].items():
                samples.append(paired_round(variants[key][0], variants["mx"][0], order, args.reps))
        print(f"Block {block+1}/4 complete", flush=True)
    print("Forward, including MX packing. Ratios above 1 favor MXFP8.")
    print(f"{'workload':22s} {'MX µs':>8s} " + " ".join(f"vs {k:>5s}" for k in backends))
    for row in rows:
        row["pairs"] = {k: aggregate(v) for k, v in row["pairs"].items()}
        first = row["pairs"]["fa2"]
        ratios = " ".join(f"{r['speedup']:7.3f}×" for r in row["pairs"].values())
        print(f"{row['name']:22s} {first['mx_ms']*1000:8.1f} {ratios}")
    return dict(suite=args.suite, seed=args.seed, replays=args.reps, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), triton=triton.__version__, sources=provenance, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("quick", "broad"), default="quick")
    parser.add_argument("--seed", type=int, default=841)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--fa4-source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.rtx_source = Path(__file__).resolve().parents[1]
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        parser.error("requires a CUDA-enabled PyTorch install and SM120 GPU")
    if args.reps <= 0 or (args.output and args.output.exists()):
        parser.error("use positive --reps and a new --output path")
    with torch.cuda.stream(torch.cuda.Stream()), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        report = run(args)
    if args.output:
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
