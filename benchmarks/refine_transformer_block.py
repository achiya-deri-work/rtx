"""Qualify independent component winners versus budgeted full-block refinement."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import rtx
from rtx.autotune import transformer as tuner

from .model_autotune import MODELS, Block, capture, compare, effort, inputs, timings


class Bound(nn.Module):
    def __init__(self, block, plan):
        super().__init__()
        self.block = block
        self.plan = plan

    def forward(self, x, tables):
        b = self.block
        return self.plan(x, b.attn, b.ffn, b.pre, b.mid, **tables)


def check_stack(x, first, second, tables, reference, plan):
    """Compare two untied layers with a real residual boundary in the same graph."""

    def compile_stack(schedule):
        def forward(value):
            for b in (first, second):
                value = schedule(value, b.attn, b.ffn, b.pre, b.mid, **tables)
            return value

        return torch.compile(
            forward,
            fullgraph=True,
            dynamic=False,
            options={"emulate_precision_casts": True, "triton.cudagraphs": False},
        )

    leaves = (x, *first.parameters(), *second.parameters())
    original = compile_stack(reference)
    selected = compile_stack(plan)
    dy = torch.randn_like(x)
    records = []
    for _ in range(5):

        def step(fn):
            out = fn(x)
            return (out.detach(), *torch.autograd.grad(out, leaves, dy))

        left, right = step(original), step(selected)
        errors = tuner.attention_plans._errors(left, right, 0.01)
        if errors is None:
            raise FloatingPointError(compare(left, right))
        records.append({"relative_l2": compare(left, right), "max_tensor": max(errors)})
        with torch.no_grad():
            x.normal_()
            dy.normal_()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("root", type=Path)
    parser.add_argument("--budget-mib", type=int, default=128)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Require a previous search, then time its winner",
    )
    parser.add_argument(
        "--check-stack",
        action="store_true",
        help="Verify two independently initialized dense layers from a cached plan",
    )
    args = parser.parse_args()
    if args.check_stack and (args.verify or MODELS[args.model].experts):
        parser.error("--check-stack is a separate dense validation phase")
    root = args.root / "cache"
    spec = MODELS[args.model]
    policy = replace(
        effort("balanced"),
        allow_saved_mxfp8=True,
        allow_residual_fusion=True,
        max_extra_saved_bytes=args.budget_mib << 20,
    )
    torch.manual_seed(810)
    b = Block(
        spec, mode="balanced", cache=root, policy=policy, backend="mxfp8", device="cuda"
    )
    x = torch.randn(
        spec.tokens, spec.width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    tables = inputs(spec, "cuda")
    modules = (b.attn, b.ffn, b.pre, b.mid)
    original = x.detach().clone()
    rng = torch.cuda.get_rng_state()
    start = time.monotonic()
    with patch.object(
        tuner,
        "_search",
        side_effect=AssertionError("block cache miss")
        if args.verify or args.check_stack
        else tuner._search,
    ) as search:
        plan = rtx.tune_transformer_block(
            x,
            *modules,
            **tables,
            depth=spec.depth,
            refinement="full",
            tuning_policy=policy,
            autotune_cache_dir=root,
        )
    assert torch.equal(rng, torch.cuda.get_rng_state())
    assert (
        torch.equal(original, x)
        and x.grad is None
        and all(p.grad is None for p in b.parameters())
    )
    result = {
        "model": args.model,
        "recipe": plan.recipe,
        "plan": plan.attention.name,
        "extra_saved_bytes": plan.extra_saved_bytes,
        "budget": policy.max_extra_saved_bytes,
        "seconds": time.monotonic() - start,
        "searched": search.called,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
    }
    print(result)
    if not args.verify and not args.check_stack:
        return
    cost = tuner._saved_cost(spec.tokens, spec.hidden, spec.depth)
    attention, choices = tuner._shortlists(x, modules, tables, policy, root, cost)
    reference = rtx.TransformerBlockPlan(
        attention[0], choices[0], tuner._layout(x, *modules[1:]), spec.depth
    )
    result.update(independent=reference.attention.name, changed=plan != reference)
    if args.check_stack:
        second = Block(
            spec, mode="off", cache=root, policy=policy, backend="mxfp8", device="cuda"
        )
        result["stack"] = check_stack(x, b, second, tables, reference, plan)
        (args.root / f"stack-{args.budget_mib}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print("worst individual tensor", max(r["max_tensor"] for r in result["stack"]))
        return
    dy = torch.randn_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        memory = [{}, {}]
        a, first, _ = capture(
            Bound(b, reference), x, tables, dy, True, memory[0], round_residual=True
        )
        other, second, _ = capture(
            Bound(b, plan), x, tables, dy, True, memory[1], round_residual=True
        )
        result["initial_errors"] = compare(first, second)
        with torch.no_grad():
            x.normal_()
            dy.normal_()
        a.replay()
        other.replay()
        result["replay_errors"] = compare(first, second)
        if max(*result["initial_errors"], *result["replay_errors"]) > 0.01:
            raise FloatingPointError(result)
        result["memory"] = memory
        assert (
            memory[1]["live_forward_bytes"] - memory[0]["live_forward_bytes"]
        ) * spec.depth <= policy.max_extra_saved_bytes
        result.update(timings(a, other, 4.0, 12))
    print(result["speedup"], result["ratios"], result["replay_errors"])
    (args.root / f"refined-{args.budget_mib}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
