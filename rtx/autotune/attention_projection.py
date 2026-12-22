"""Budgeted QKV schedule screening. Only a complete attention comparison can promote."""

import time
from dataclasses import replace

import torch

from .._attention_projection import (
    PANEL_STRIDE,
    _projection_options,
    project,
    split_fits,
)
from .._qk_mxfp8_schedule import PLANS, panel_bucket
from . import attention_plans


def _operands(tensors, mask, combined):
    """Use the exact GEMM shapes. The final comparison includes concatenation and norm."""
    cross = len(tensors) > 9
    if combined and not cross:
        groups = [(0, (1, 2, 3))]
    else:
        source = 9 if cross else 0
        groups = [(0, (1,))]
        groups.extend(
            [(source, (2, 3))] if combined else [(source, (2,)), (source, (3,))]
        )
    pairs = []
    for i, indices in groups:
        value = tensors[i].detach().requires_grad_(mask[i])
        weights = [tensors[j].detach() for j in indices]
        weight = torch.cat(weights) if len(indices) > 1 else weights[0]
        weight.requires_grad_(any(mask[j] for j in indices))
        pairs.append((value, weight))
    return pairs


def _probe(pairs):
    gen = torch.Generator(device=pairs[0][0].device).manual_seed(1947)
    adjoints = [
        torch.randn(x.size(0), w.size(0), device=x.device, dtype=x.dtype, generator=gen)
        if x.requires_grad or w.requires_grad
        else None
        for x, w in pairs
    ]

    def run(code):
        outputs = []
        for (x, w), dy in zip(pairs, adjoints, strict=True):
            y = project(x, w, "mxfp8", code)
            outputs.append(y.detach())
            if dy is not None:
                leaves = tuple(t for t in (x, w) if t.requires_grad)
                outputs.extend(torch.autograd.grad(y, leaves, dy))
        return tuple(outputs)

    return run


def _proposals(shapes, training, panel=0, weights=(), scratch_bytes=0, capacity=0):
    # One coordinate per probe. Keep low budgets diverse across all three
    # products before extending traversal, pipeline depth and packing.
    dimensions = (
        (
            640,
            768,
            1,
            16,
            128,
            896,
            2,
            256,
            32,
            3,
            5,
            1024,
            4,
            384,
            48,
            6,
            8,
            7,
            512,
            64,
        )
        if training
        else (1, 2, 3, 5, 4, 6, 8, 7)
    )
    return [
        code
        for code in dimensions
        if split_fits(code, panel, weights, scratch_bytes, capacity)
        and all(_projection_options(*shape, code)[0] is not None for shape in shapes)
    ]


def _finalists(screen, count):
    gains = {}
    for code, (row,) in screen.items():
        timing = row["timing"]
        a, b = (timing["median_us"][arm] for arm in "AB")
        if 0 < b < a and min(timing["block_speedups"]) > 0.99:
            gains[code] = a / b
    ranked = sorted(gains, key=gains.get, reverse=True)
    if not ranked:
        return []
    # Each proposal changes a disjoint field, except alternatives on the
    # same axis. Retest the composition against the unchanged panel.
    composed = sum(
        next((c for c in ranked if c & mask), 0) for mask in (15, 112, 896, 1024)
    )
    return list(dict.fromkeys((composed, *ranked)))[:count]


def measure(args, mask, examples, choices, policy):
    start = time.monotonic()
    workspace = attention_plans.TrialWorkspace()
    remaining = policy.max_trials

    def budget(trials):
        return replace(
            policy,
            max_trials=trials,
            max_seconds=max(1.0e-6, policy.max_seconds - (time.monotonic() - start)),
        )

    # Compare separate and combined projections, including causal traversal.
    # Always retain plan zero as the reference and the quick CuTe opening.
    cute = [c for c in choices if PLANS[c].cute]
    opening = tuple(dict.fromkeys((0, *(c for c in cute if PLANS[c].combined), *cute, *choices)))
    limit = min(len(opening), max(2, policy.max_trials // 3))
    winner, trials = 0, {}
    if limit > 1:
        winner, trials = attention_plans.measure(
            examples, opening[:limit], budget(limit), workspace=workspace
        )
    remaining -= limit
    if remaining < 3 or time.monotonic() - start >= policy.max_seconds:
        return winner, trials

    combined = args[-1].qkv_projection == "combined" or PLANS[winner].combined
    pairs = _operands(args[0], mask, combined)
    shapes = {(x.size(0), w.size(0), x.size(1)) for x, w in pairs}
    if any(_projection_options(*shape)[0] is None for shape in shapes):
        return winner, trials
    grad = any(x.requires_grad or w.requires_grad for x, w in pairs)
    cu, bound = args[1:3]
    if len(args[0]) > 9:
        cu, bound = cu[0], bound[0]
    capacity = panel_bucket(args[0][0].size(0), cu.numel() - 1, bound)[0]
    probes = _proposals(
        shapes, grad, winner, args[0][1:4], args[-1].max_extra_scratch_bytes, capacity
    )
    nfinal = 2 if remaining >= 8 else 1
    probes = probes[: remaining - nfinal - 1]
    if not probes:
        return winner, trials
    _, screens = attention_plans.measure(
        [(1, _probe(pairs))], (0, *probes), budget(len(probes) + 1), workspace=workspace
    )
    finalists = [winner + PANEL_STRIDE * code for code in _finalists(screens, nfinal)]
    base = winner
    if finalists and time.monotonic() - start < policy.max_seconds:
        winner, validation = attention_plans.measure(
            examples,
            (base, *finalists),
            budget(len(finalists) + 1),
            workspace=workspace,
            baseline=base,
        )
        trials.update(validation)
    return (
        winner,
        trials,
        {
            "projection_screen": screens,
            "projection_base": base,
            "projection_finalists": finalists,
        },
    )
