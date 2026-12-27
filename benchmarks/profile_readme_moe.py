"""Attribute the published MoE paths and isolate the E32 shared down projection."""

import argparse
import gc
import gzip
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from rtx.mlp import MXFP8MLPConfig
from rtx.moe import MXFP8MoEConfig, mxfp8_routed_experts
from rtx.routing import BalancedRouting

from .readme_bench import CASES, capture, compare, errors, inputs, layers, summarize


def profile_graphs(graphs):
    result = {}
    for phase in ("forward", "backward"):

        def replay(phase=phase):
            if phase == "backward":
                graphs["forward"].replay()
            graphs[phase].replay()

        for _ in range(8):
            replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(6):
                replay()
            torch.cuda.synchronize()
        result[phase] = [
            (event.name, event.time_range.start, event.time_range.end, event.device_resource_id)
            for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
    return result


def spans(trace, bf16):
    """Split six sequential replays by the known forward launch count."""
    events = sorted(trace["backward"], key=lambda event: event[1])
    fwd, r = divmod(len(trace["forward"]), 6)
    step, s = divmod(len(events), 6)
    if r or s or step <= fwd:
        raise ValueError("Variable launch counts, inspect trace manually")
    for start in range(0, len(events), step):
        a, b = events[start : start + fwd], events[start + fwd : start + step]
        end = max(t for _, _, t, _ in b)
        row = {"fwd": max(t for _, _, t, _ in a) - a[0][1], "bwd": end - b[0][1]}
        if not bf16:
            # These boundaries identify the grouped and panel schedules from
            # the scorecard. Fail explicitly if a new kernel family wins.
            first = next(
                (
                    i
                    for i, (n, *_) in enumerate(b)
                    if any(
                        tag in n
                        for tag in ("ExpertQuantPortfolio", "BackwardWeightQuant", "RouteFromIndex")
                    )
                ),
                None,
            )
            last = next(
                (i for i, (n, *_) in enumerate(b) if "RoutedMovement" in n or "TokenReduce" in n), None
            )
            if first is None or last is None or first >= last:
                raise ValueError("Unrecognized routed backward schedule")

            def elapsed(*tags, kernels=b[first:last]):
                return sum(t - s for n, s, t, _ in kernels if any(tag in n for tag in tags))

            row.update(
                shared_cast=b[first][1] - b[0][1],
                routed=b[last][2] - b[first][1],
                router_add=end - b[last][2],
                gemms=elapsed("MXFP8Gemm", "PersistentExpertDW", "PingPongGemm"),
                derivative=elapsed("Derivative", "Recompute"),
                route_grad=elapsed("RouteGradient", "RouteFromIndex"),
                dy_pack=elapsed("RoutedDYQuant"),
                fused_down=sum(t - s for n, s, t, _ in a if "MXFP8LinearFwdKernel" in n),
            )
        yield {k: round(v, 3) for k, v in row.items()}


def ablation(fmt, cache):
    source = Path(__file__).resolve().parents[1] / "docs/readme_bench/tuning.json.gz"
    with gzip.open(source) as f:
        configs = {
            e["phase"]: MXFP8MLPConfig.from_dict(e["config"])
            for e in json.load(f)
            if e["family"] == "mxfp8_recompute_mlp" and e["problem"]["k"] == 512
        }
    old = configs["train"]
    new = replace(
        old,
        **{name: getattr(configs["forward"], name) for name in ("down_backend", "down_gemm", "down_quant")},
    )
    model, x, dy = inputs("e32", fmt, cache)
    if fmt == "nvfp4":
        model.autotune_experts_(x, phase="train")

    def record(config):
        model._shared_spec = None
        model.shared_config = config
        run = torch.compile(model, fullgraph=True, dynamic=False)
        return capture((lambda: run(x), lambda: run(x), (x, *model.parameters())), dy)

    a, av, *_ = record(old)
    b, bv, *_ = record(new)
    error = max(errors(av, bv))
    measurement = compare(a, b, {"case": "e32", "format": fmt})
    print(fmt, "max relative L2", error, summarize(measurement["groups_ms"]))
    return {"max_relative_l2": error, **measurement}


def routed_comparison(case, root, candidate):
    """A/B only the expert kernels with one frozen router assignment."""
    _, tokens, *_ = CASES[case]
    source = Path(__file__).resolve().parents[1] / "docs/readme_bench/tuning.json.gz"
    with gzip.open(source) as f:
        old = next(
            e["config"]
            for e in json.load(f)
            if e["family"] == "mxfp8_balanced_experts"
            and e["phase"] == "train"
            and e["problem"]["m"] == tokens
        )
    model, x, dy = inputs(case, "mxfp8", root / "cache")
    with torch.no_grad():
        ids, weights, inverse = model.router(x)
    route = BalancedRouting(ids, weights.requires_grad_(), inverse)
    gu, down = model.gate_up.weight, model.down.weight

    def record(values):
        config = MXFP8MoEConfig.from_dict(values)

        def project(x, gu, down, route):
            return mxfp8_routed_experts(x, gu, down, route, config=config)

        compiled = torch.compile(project, fullgraph=True, dynamic=False)

        def run():
            return compiled(x, gu, down, route)

        grad = dy.float()
        leaves = (x, gu, down, weights)
        torch.autograd.grad(run(), leaves, grad)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = run()
        live = torch.cuda.memory_allocated() - baseline
        torch.autograd.grad(y, leaves, grad)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        graphs, values, joint, _ = capture((run, run, leaves), grad)
        return graphs, values, joint, {"forward_live": live, "training_peak": peak}

    a, av, _aj, ma = record(old)
    b, bv, _bj, mb = record(candidate)
    residual = errors(av[:-1], bv[:-1])
    if max(residual) > 0.006:
        raise ValueError(f"Expert mismatch on {case} {residual}")
    result = compare(a, b, {"case": case, "format": "mxfp8"})
    result.update(relative_l2=residual, allocated_bytes={"A": ma, "B": mb})
    print(
        case,
        residual,
        ma,
        mb,
        {k: v["speedup"] for k, v in summarize(result["groups_ms"]).items()},
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--panels", type=Path, help="Compare the saved panel schedules from an exported tuning.json.gz"
    )
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    if args.panels:
        with gzip.open(args.panels) as f:
            entries = json.load(f)
        with torch.cuda.stream(torch.cuda.Stream()):
            for case in ("e32", "e60", "e100"):
                torch._dynamo.reset()
                config = next(
                    e["config"]
                    for e in entries
                    if e["family"] == "mxfp8_balanced_experts"
                    and e["phase"] == "train"
                    and e["problem"]["m"] == CASES[case][1]
                )
                output = routed_comparison(case, root, config)
                (root / f"routed_{case}.json").write_text(json.dumps(output))
        return
    result = {"spans_us": {}, "e32_shared": {}}
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in ("e32", "e60", "e100"):
            for fmt in ("mxfp8", "nvfp4"):
                torch._dynamo.reset()
                a, b, dy, _ = layers(case, fmt, root / "cache", shared_mode="selected_direct")
                for label, ops in (("bf16", a), (fmt, b)):
                    name = f"{case}_{label}"
                    if name in result["spans_us"]:
                        continue
                    graphs, *_ = capture(ops, dy)
                    trace = profile_graphs(graphs)
                    result["spans_us"][name] = list(spans(trace, label == "bf16"))
                    del graphs
                gc.collect()
        for fmt in ("mxfp8", "nvfp4"):
            torch._dynamo.reset()
            result["e32_shared"][fmt] = ablation(fmt, root / "cache")
    (root / "moe_profile.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
