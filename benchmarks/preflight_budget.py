"""Measure explicit block preflight, partial continuation and final paired execution."""

import argparse
import os
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

import rtx
from rtx.autotune import transformer as tuner

from .model_autotune import MODELS, Block, capture, effort, inputs, timings
from .refine_transformer_block import Bound
from .tuning_regression import metadata, observe, write


def measure(args, root, seconds, limit):
    spec = MODELS[args.model]
    policy = replace(
        effort("quick"), allow_saved_mxfp8=True, max_extra_saved_bytes=128 << 20
    )
    torch.manual_seed(810)
    block = Block(
        spec, mode="balanced", cache=root, policy=policy, backend="mxfp8", device="cuda"
    )
    x = torch.randn(
        spec.tokens, spec.width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    tables = inputs(spec, "cuda")
    state = torch.cuda.get_rng_state()
    saved = x.detach().clone()
    stages = []

    def track(name):
        fn = getattr(tuner, name)

        def run(*a, **kw):
            t = time.monotonic()
            value = fn(*a, **kw)
            row = {"name": name, "seconds": time.monotonic() - t}
            if name == "_search":
                row["report"] = value[-1]
            stages.append(row)
            print(name, row["seconds"], flush=True)
            return value

        return patch.object(tuner, name, run)

    family = "_sparse" if spec.experts else "_dense"
    shortlist = getattr(tuner, family)

    def lookup(x, inputs, ffn, *rest):
        if args.materialize:
            _, z = inputs()
            if spec.experts:
                ffn.router(z)
        return shortlist(x, inputs, ffn, *rest)

    extra = {} if seconds is None else {"max_preflight_seconds": seconds}
    torch.cuda.synchronize()
    with (
        track("_shortlists"),
        track("_capture"),
        track("_search"),
        patch.object(tuner, family, lookup),
    ):
        t = time.monotonic()
        plan = rtx.tune_transformer_block(
            x,
            block.attn,
            block.ffn,
            block.pre,
            block.mid,
            **tables,
            depth=spec.depth,
            tuning_policy=policy,
            autotune_cache_dir=root,
            max_block_trials=limit,
            refinement=getattr(args, "refinement", "full"),
            **extra,
        )
        torch.cuda.synchronize()
        elapsed = time.monotonic() - t
    assert torch.equal(state, torch.cuda.get_rng_state()) and torch.equal(x, saved)
    assert x.grad is None and all(p.grad is None for p in block.parameters())
    return (block, plan, x, tables), {
        "seconds": elapsed,
        "stages": stages,
        "budget": seconds,
        "refinement": getattr(args, "refinement", "full"),
        "limit": limit,
        "attention": plan.attention.index,
        "routing_guard": (
            "seed"
            if plan._ffn.seed_shared
            else "preserved"
            if plan._ffn.routing
            else "unchanged"
        ),
        "recipe": plan.recipe,
        "extra_bytes": plan.extra_saved_bytes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--seconds", type=float)
    p.add_argument("--refinement", choices=("full", "selective"), default="selective")
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--compile-workers", type=int, default=0)
    p.add_argument("--compile-depth", type=int, default=2)
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--compare-refinement",
        action="store_true",
        help="Compare selective with full on the same cached components",
    )
    p.add_argument(
        "--match-shared",
        action="store_true",
        help="Reuse the reference shared MLP only after choosing both plans",
    )
    p.add_argument("--ready", action="store_true")
    p.add_argument("--materialize", action="store_true")
    args = p.parse_args()
    if args.compare_refinement:
        if (
            args.refinement != "selective"
            or args.seconds is not None
            or args.reference
            or args.ready
            or args.match_shared
        ):
            p.error(
                "--compare-refinement requires --refinement selective and a separate cold run"
            )
        args.reference = args.root
    if args.match_shared and (
        not args.reference or args.ready or not MODELS[args.model].shared
    ):
        p.error("--match-shared needs a shared expert and --reference")
    args.root.mkdir(parents=True, exist_ok=True)
    env = metadata()
    env.pop("uuid")
    before = observe()
    scope = nullcontext()
    if args.compile_workers:
        from rtx.autotune import compile_ahead

        os.environ.setdefault("RTX_CUTE_OBJECT_CACHE_DIR", str(args.root / "objects"))
        scope = compile_ahead(workers=args.compile_workers, depth=args.compile_depth)
    started = time.monotonic()
    with scope as pool:
        candidate, result = measure(args, args.root / "cache", args.seconds, args.trials)
    result["wall_s"] = time.monotonic() - started
    if pool is not None:
        result["compile_ahead"] = {
            "workers": args.compile_workers,
            "depth": args.compile_depth,
            "stats": pool.stats,
            "errors": pool.errors,
        }
    result.update(env=env, before=before, after=observe(), model=args.model)
    output = args.root / f"{args.name}.json"
    write(output, result)
    print("setup", result["seconds"], flush=True)
    if args.ready:
        block, plan, x, tables = candidate
        dy = torch.randn_like(x)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            start = time.monotonic()
            graph, values, _ = capture(
                Bound(block, plan), x, tables, dy, True, round_residual=True
            )
            torch.cuda.synchronize()
            result["ready_s"] = result["seconds"] + time.monotonic() - start
            result["materialized"] = args.materialize
            result["norms"] = []
            for _ in range(2):
                graph.replay()
                norms = torch.stack([v.float().norm() for v in values])
                if not norms.isfinite().all():
                    raise FloatingPointError("non-finite replay")
                result["norms"].append(norms.tolist())
                with torch.no_grad():
                    x.normal_()
                    dy.normal_()
        print("ready", result["ready_s"])
        write(output, result)
        return
    if args.reference:
        control, other = measure(
            argparse.Namespace(**{**vars(args), "refinement": "full"})
            if args.compare_refinement
            else args,
            args.reference / "cache",
            None,
            4,
        )
        if args.compare_refinement:
            if any(s["name"] == "_search" for s in result["stages"]):
                raise RuntimeError("warm the selective plan before comparing")
            result["same_components"] = True
        elif any(s["name"] == "_search" for s in other["stages"]):
            raise RuntimeError("expected a cached uncapped control")
        a, b = control[0], candidate[0]
        if args.match_shared:
            b.ffn._shared_spec = a.ffn._shared_spec
            result["matched_shared"] = True
        assert all(
            torch.equal(u, v)
            for u, v in zip(a.parameters(), b.parameters(), strict=True)
        )
        x, tables = candidate[2:]
        assert torch.equal(control[2], x)
        dy = torch.randn_like(x)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graphs = []
            for block, plan, _, _ in (control, candidate):
                graphs.append(
                    capture(
                        Bound(block, plan), x, tables, dy, True, round_residual=True
                    )
                )
            result["errors"] = []
            for _ in range(2):
                for graph, _, _ in graphs:
                    graph.replay()
                errors = tuner.attention_plans._errors(graphs[0][1], graphs[1][1], 0.01)
                if errors is None:
                    raise FloatingPointError("compiled block or gradient mismatch")
                result["errors"].append(errors)
                with torch.no_grad():
                    x.normal_()
                    dy.normal_()
            result["paired"] = timings(graphs[0][0], graphs[1][0], 4.0, 12)
            result["control"] = other
        write(output, result)
        print("speedup", result["paired"]["speedup"])


if __name__ == "__main__":
    main()
