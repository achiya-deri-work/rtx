"""Time the stages of benchmarks.preflight_budget with its normal CLI and fixtures."""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from cutlass.base_dsl.compiler import Compiler

from rtx.autotune import runtime, self_attention, transformer

from . import preflight_budget as bench
from .model_autotune import compare
from .tuning_regression import evaluate_timing


def assignment_probe(block, plan, fixed, tables, batches, router_trial):
    """Compare effective hard token sets while varying one part of the prefix."""

    def prefix(x, schedule, router, spec=None):
        branch = block.attn(block.pre(x.float()).bfloat16(), plan=schedule, **tables)
        z = block.mid((x + branch).float()).bfloat16()
        return z, (router(z) if spec is None else router._flat(z, spec)).expert_ids

    def assignments(ids, tokens):
        mask = torch.zeros((len(ids), tokens), device=ids.device, dtype=torch.bool)
        mask.scatter_(1, ids.long(), True)
        return mask

    def changes(a, b):
        delta = a ^ b
        return {
            "tokens": delta.any(0).sum().item(),
            "removed_by_expert": (delta & a).sum(1).tolist(),
        }

    run = torch.compile(
        prefix,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )
    rows = []
    other = fixed.block if router_trial else fixed
    for x in batches:
        z, ids = run(x, plan.attention, block.ffn.router, plan._ffn.routing)
        ref_plan = (
            plan.attention
            if router_trial
            else type(plan.attention)(plan.attention.signature, 0)
        )
        ref_z, ref_ids = run(x, ref_plan, other.ffn.router)
        _, alt_ids = run(x, ref_plan, block.ffn.router, plan._ffn.routing)
        a, b, c = (assignments(i, len(x)) for i in (ids, ref_ids, alt_ids))
        rows.append(
            {
                "different_input_values": (z != ref_z).sum().item(),
                "both": changes(a, b),
                "attention_only": changes(a, c),
                "router_only": changes(c, b),
            }
        )
    return rows


def reload_plan():
    """Reuse the exact preflight and pair it with tuning disabled in a new process."""
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=bench.MODELS)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Keep cross-plan discrepancies for investigation and mark the comparison unqualified",
    )
    parser.add_argument(
        "--router-trial",
        help="Diagnostic only. Compare one observed routing configuration against the selected plan.",
    )
    parser.add_argument(
        "--fixed-routes",
        type=int,
        default=0,
        help="Diagnostic batches including the two original replays",
    )
    parser.add_argument("--preserve-forward", action="store_true")
    parser.add_argument("--seed-attention", action="store_true")
    args = parser.parse_args(sys.argv[2:])
    if args.preserve_forward and not bench.MODELS[args.model].experts:
        parser.error("--preserve-forward requires an MoE block")
    if args.fixed_routes and (
        args.fixed_routes < 2
        or not args.diagnostic
        or not bench.MODELS[args.model].experts
    ):
        parser.error(
            "--fixed-routes requires --diagnostic, MoE and at least two batches"
        )
    args.materialize = False
    cold = json.loads((args.root / "cold.json").read_text())
    args.refinement = cold.get("refinement", "full")
    env = bench.metadata()
    env.pop("uuid")
    if env != cold["env"] or cold["model"] != args.model or cold["budget"] is not None:
        raise RuntimeError("preflight environment or model changed")
    cache = args.root / "cache"

    def winners():
        return {
            p.relative_to(cache): p.read_bytes()
            for p in (cache / "runtime_winners").rglob("*.json")
        }

    prior = winners()
    before = bench.observe()
    (block, plan, x, tables), row = bench.measure(args, cache, None, cold["limit"])
    if [s["name"] for s in row["stages"]] != ["_shortlists"] or any(
        row[k] != cold[k] for k in ("attention", "recipe", "extra_bytes")
    ):
        raise RuntimeError("expected exact block cache hit")
    row.update(env=env, model=args.model, before=before)
    if args.seed_attention:
        from dataclasses import replace

        row["original_attention"] = plan.attention.index
        plan = replace(plan, attention=plan.attention._replace(index=0))
        row["attention"] = 0
    if args.preserve_forward and not args.router_trial:
        from dataclasses import replace

        from rtx.routing import RoutingKernelConfig

        (chosen,) = (cache / "runtime_winners/balanced_routing").rglob("*.json")
        router = block.ffn.router
        c = RoutingKernelConfig.from_dict(json.loads(chosen.read_text())["config"])
        router.config = replace(
            c,
            forward=router.config.forward,
            flat_row_backend="cta",
            flat_column_shards_forward=0,
        )
        router.sinkhorn_config = router.config.forward
        router.autotune = "off"
        router.affinity_layout = "scalar"
        router._refresh_selection_spec()
        row["preserve_forward"] = True
    original_state = block.state_dict()
    parameter_names = [k for k, _ in block.named_parameters()]
    dy = torch.randn_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if args.fixed_routes:
            from .fixed_route_probe import RecordAssignments

            block.ffn.router = RecordAssignments(block.ffn.router, x)
        start = time.monotonic()
        b, tuned, step_b = bench.capture(
            bench.Bound(block, plan), x, tables, dy, True, round_residual=True
        )
        row["ready_s"] = row["seconds"] + time.monotonic() - start
        row["peak_allocated"] = torch.cuda.max_memory_allocated()
        if not prior or winners() != prior:
            raise RuntimeError("winner cache changed on reload")
        if args.router_trial:
            from rtx.routing import RoutingKernelConfig

            (journal,) = (cache / "routing_effort").rglob("observations.jsonl")
            (trial,) = (
                obs
                for obs in map(json.loads, journal.read_text().splitlines())
                if obs["config_id"] == args.router_trial
                and obs["outcome"]["status"] == "ok"
            )
            candidate = bench.Block(
                bench.MODELS[args.model],
                mode="balanced",
                cache=cache,
                policy=(
                    block.ffn.router.inner if args.fixed_routes else block.ffn.router
                ).tuning_policy,
                backend="mxfp8",
                device="cuda",
            )
            candidate.load_state_dict(original_state)
            router = candidate.ffn.router
            (affinity,) = (cache / "runtime_winners/balanced_router_affinity").rglob(
                "*.json"
            )
            router.affinity_layout = json.loads(affinity.read_text())["config"][
                "layout"
            ]
            router.autotune = "off"
            router.config = RoutingKernelConfig.from_dict(trial["config"])
            if args.preserve_forward:
                from dataclasses import replace

                router.config = replace(
                    router.config, flat_row_backend="cta", flat_column_shards_forward=0
                )
                row["preserve_forward"] = True
            router.sinkhorn_config = router.config.forward
            router._refresh_selection_spec()
            fixed = bench.Bound(candidate, plan)
            row["router_trial"] = trial["config_id"]
        else:
            fixed = bench.Block(
                bench.MODELS[args.model],
                mode="off",
                cache=cache,
                policy=None,
                backend="mxfp8",
                device="cuda",
            )
            fixed.load_state_dict(original_state)
        if args.fixed_routes:
            other = fixed.block if args.router_trial else fixed
            other.ffn.router = RecordAssignments(other.ffn.router, x)
        a, ref, step_a = bench.capture(fixed, x, tables, dy, True, round_residual=True)
        row["checks"] = []
        row["tensors"] = ["output", "dx", *parameter_names]
        row["qualified"] = True

        def errors(expected, actual, *, between=False):
            result = transformer.attention_plans._errors(expected, actual, float("inf"))
            if result is None:
                raise FloatingPointError("output or gradient mismatch")
            if max(result) > 0.01:
                row["qualified"] = False
                if not (between and args.diagnostic):
                    raise FloatingPointError(
                        f"relative L2 {max(result)} for {row['tensors'][result.index(max(result))]}"
                    )
            return result

        batches = []
        gradients, dynamic, observed = [], [], []
        for i in range(args.fixed_routes or 2):
            if i:
                with torch.no_grad():
                    x.normal_()
                    dy.normal_()
            if args.diagnostic:
                batches.append(x.detach().clone().requires_grad_())
            expected_a, expected_b = step_a(), step_b()
            a.replay()
            b.replay()
            row["checks"].append(
                {
                    "between": errors(ref, tuned, between=True),
                    "aggregate": compare(ref, tuned),
                    "challenger" if args.router_trial else "off": errors(
                        expected_a, ref
                    ),
                    "tuned": errors(expected_b, tuned),
                }
            )
            if args.fixed_routes:
                from .fixed_route_probe import metrics

                observed.append(
                    (block.ffn.router.inverse.clone(), other.ffn.router.inverse.clone())
                )
                gradients.append(dy.detach().clone())
                dynamic.append(metrics(row["tensors"], ref, tuned))
            del expected_a, expected_b
        if args.router_trial:
            a, b = b, a
        row["paired"] = evaluate_timing(a, b, 6 if x.size(0) <= 8192 else 2, 4.0)
        if args.fixed_routes:
            block.ffn.router = block.ffn.router.inner
            other.ffn.router = other.ffn.router.inner
            from .fixed_route_probe import probe

            row["fixed_routes"] = probe(
                block,
                plan,
                fixed,
                tables,
                batches,
                gradients,
                args.router_trial,
                row["tensors"],
                dynamic,
                observed,
            )
        if args.diagnostic and bench.MODELS[args.model].experts:
            row["assignments"] = assignment_probe(
                block, plan, fixed, tables, batches, args.router_trial
            )
        if (
            not row["qualified"]
            and not args.router_trial
            and bench.MODELS[args.model].experts
        ):
            fixed.ffn.router = block.ffn.router
            _matched_graph, values, _matched_step = bench.capture(
                fixed, x, tables, dy, True, round_residual=True
            )
            row["matched_router"] = errors(values, tuned, between=True)
    row["after"] = bench.observe()
    bench.write(args.root / f"{args.name}.json", row)
    print(
        "speedup" if row["qualified"] else "unqualified diagnostic ratio",
        row["paired"]["speedup"],
    )


def main():
    events = []
    start = time.monotonic()
    write = bench.write

    def report(path, data):
        write(path, {**data, "intervals": list(events)})

    with ExitStack() as stack:

        def track(module, name, label):
            original = getattr(module, name)

            @wraps(original)
            def logged(*args, **kwargs):
                tag = (
                    args[0].__name__
                    if label == "tuner" and hasattr(args[0], "__name__")
                    else label
                )
                begin = time.monotonic()
                try:
                    return original(*args, **kwargs)
                finally:
                    end = time.monotonic()
                    events.append([tag, begin - start, end - start])
                    if label != "cute":
                        print(tag, round(end - begin, 4), flush=True)

            stack.enter_context(patch.object(module, name, logged))

        track(Compiler, "compile", "cute")
        track(runtime, "run_runtime_tuner", "tuner")
        track(self_attention, "select_plan", "attention")
        track(transformer, "_sparse", "experts")
        track(transformer, "_dense", "dense")
        track(transformer, "_capture", "capture")
        track(bench, "measure", "measure")
        track(bench, "capture", "graph")
        stack.enter_context(patch.object(bench, "write", report))
        if sys.argv[1:2] == ["reload"]:
            reload_plan()
        else:
            bench.main()


if __name__ == "__main__":
    main()
