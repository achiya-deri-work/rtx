"""Paired CUDA graph comparisons of fixed and adaptive token coverage on identical scores."""

import argparse
import json
import sys
from pathlib import Path

import torch
from paired_bench import measure

import rtx
from benchmarks.cute49_trials import observe
from rtx._constrained_plan import adaptive
from rtx.constrained import _schedule


def run(n):
    torch.manual_seed(442)
    model = rtx.ConstrainedRouter(
        768, 36, min_routes=3, max_routes=16, mean_routes=6, device="cuda"
    )
    x = torch.randn(n, 768, device="cuda", dtype=torch.bfloat16)
    cap = model._capacity(n)

    def fixed(t):
        return _schedule(t, cap, 3, 16, 64)

    def dynamic(t):
        return adaptive(t, cap, 3, 16, 64)

    with torch.no_grad():
        scores = model.transport(x)
        refs = []
        for name in ("zero", "learned", "skew"):
            if name != "zero":
                torch.nn.init.normal_(model.projection_weight, std=0.02)
                scores.copy_(model.transport(x))
            if name == "skew":
                scores[: n // 8] -= 2
            ids, loads, rounds = dynamic(scores)
            assert torch.equal(ids, fixed(scores)), name
            assert loads.min() >= 3 and loads.max() <= 16
            refs.append(
                {
                    "case": name,
                    "rounds": rounds.item(),
                    "min": loads.min().item(),
                    "max": loads.max().item(),
                }
            )
        scores.copy_(model.transport(x))
        graphs = []
        for fn in (fixed, dynamic):
            fn(scores)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = fn(scores)
            graphs.append((graph, result))
        for _ in range(2):
            scores.copy_(model.transport(x.normal_()))
            for g, _ in graphs:
                g.replay()
            assert torch.equal(graphs[0][1], graphs[1][1][0])
        print(refs, flush=True)
        return measure(
            *(g.replay for g, _ in graphs),
            metadata={
                "n": n,
                "capacity": cap,
                "expert_count": 36,
                "cases": refs,
                "measured_rounds": graphs[1][1][2].item(),
                "device": torch.cuda.get_device_name(),
                "command": " ".join(sys.argv[:1]).split("/")[-1],
                "torch": str(torch.__version__),
            },
            gap=4,
            warmup=2,
            repeats=2,
            observe=observe,
        )


def layer(n):
    torch.manual_seed(442)
    model = rtx.ConstrainedMoE(
        768,
        36,
        128,
        shared_hidden_features=256,
        num_shared_experts=0,
        min_routes=3,
        max_routes=16,
        mean_routes=6,
        device="cuda",
        backend="mxfp8",
    )
    torch.nn.init.normal_(model.router.projection_weight, std=0.02)
    x = torch.randn(n, 768, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    leaves = (x, *model.parameters())
    graphs = []
    results = []
    for mode in ("fixed", "adaptive"):
        model.router.repair_execution = mode
        compiled = torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

        def run(fn=compiled):
            y = fn(x)
            return (y, *torch.autograd.grad(y, leaves, dy))

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run()
        graphs.append(graph)
        results.append(out)
    for g in graphs:
        g.replay()
    errors = [
        float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-12))
        for a, b in zip(*results, strict=True)
    ]
    print(errors, flush=True)
    if not max(errors) < 0.005:
        raise ValueError("Adaptive and fixed layers disagree")
    return measure(
        *(g.replay for g in graphs),
        metadata={
            "n": n,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "command": "benchmarks.constrained_repair --layer",
            "relative_l2": errors,
            "phase": "forward and backward",
            "backend": "mxfp8",
            "seed": 442,
        },
        gap=4,
        warmup=2,
        repeats=2,
        observe=observe,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--layer", action="store_true")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = layer(3072) if args.layer else run(3072)
    print(result["summary"])
    args.output.write_text(json.dumps(result))
