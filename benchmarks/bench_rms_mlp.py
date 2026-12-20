"""Pair RMSNorm producer policies against a compiled pre-norm MXFP8 SwiGLU.

Put the GPU benchmarking skill's paired_bench.py on PYTHONPATH.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from paired_bench import measure

import rtx
from benchmarks.packed_training_memory import observe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--warps", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--pingpong", action="store_true")
    args = parser.parse_args()
    m, k = args.tokens, args.width
    torch.manual_seed(149)
    layer = rtx.MXFP8MLP(k, 2 * k, device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(k, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    leaves = (x, w, *layer.parameters())
    modes = ("incumbent", "standard", "dual", "checkpointed")

    if args.pingpong:
        from rtx._mlp_schedules import training_default
        from rtx.autotune.pingpong import mlp

        layer.config = mlp(training_default(m, k, 2 * k, k), gate=True)
        modes = ("incumbent", "checkpointed", "checkpointed_fused")

    def block(x, w, mode):
        if mode == "incumbent":
            return layer(F.rms_norm(x.float(), (k,), w, 1e-5).bfloat16())
        return layer(x, norm_weight=w, norm_policy=mode, norm_warps=args.warps)

    compiled = torch.compile(
        block, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )

    def step(mode):
        y = compiled(x, w, mode)
        return (y, *torch.autograd.grad(y, leaves, dy))

    info = {
        "command": sys.argv,
        "shape": [m, k, 2 * k, k],
        "seed": 149,
        "torch": str(torch.__version__),
        "device": observe(),
    }
    report = {"metadata": info, "memory": {}, "errors": {}, "timings": {}}
    for mode in modes:
        for _ in range(3):
            step(mode)
    torch.cuda.synchronize()
    ref = step("checkpointed" if args.pingpong else "standard")
    for mode in modes:
        actual = step(mode)
        metrics = []
        for a, b in zip(actual, ref, strict=True):
            diff = a.float() - b.float()
            metrics.append(
                {
                    "linf": diff.abs().max().item(),
                    "relative_l2": (diff.norm() / b.float().norm()).item(),
                }
            )
            if not torch.isfinite(a).all() or (
                mode != "incumbent" and not torch.equal(a, b)
            ):
                raise RuntimeError((mode, metrics))
        report["errors"][mode] = metrics
        del actual, a, b, diff
    del ref
    for mode in modes:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = compiled(x, w, mode)
        live = torch.cuda.memory_allocated() - base - y.nbytes
        grad = torch.autograd.grad(y, leaves, dy)
        peak = torch.cuda.max_memory_allocated() - base
        del grad, y
        samples = []
        for _ in range(8):
            step(mode)
            torch.cuda.synchronize()
            samples.append(torch.cuda.memory_allocated() - base)
        if any(samples):
            raise RuntimeError((mode, "unexpected retained allocation", samples))
        report["memory"][mode] = {
            "retained_excluding_output": live,
            "peak_over_base": peak,
            "base": base,
            "growth": samples,
        }
    print(report["memory"])
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for which in ("forward", "joint"):
            for mode in modes:
                # Compiled scratch and runners are owned by the current stream.
                for _ in range(3):
                    step(mode)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    result = compiled(x, w, mode) if which == "forward" else step(mode)
                graphs[which, mode] = g, result
                g.replay()
                if not torch.isfinite(
                    result if which == "forward" else result[0]
                ).all():
                    raise ValueError("nonfinite graph output")
    stream.synchronize()
    for which in ("forward", "joint"):
        for mode in modes[1:]:
            if which == "forward" and mode == "checkpointed_fused":
                continue
            pair = measure(
                graphs[which, "incumbent"][0].replay,
                graphs[which, mode][0].replay,
                metadata=dict(
                    info, boundary=which, reference="incumbent", candidate=mode
                ),
                gap=4.0,
                repeats=8,
                warmup=4,
                observe=observe,
            )
            report["timings"][which + "-" + mode] = pair
            print(which, mode, pair["summary"])
            args.output.write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
