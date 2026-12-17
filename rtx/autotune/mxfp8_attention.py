"""Opt-in offline schedule selection for private projected MX attention.

This module runs outside autograd and graph capture. Pass the chosen schedule
as a host scalar into the private projected operator. No precision search.
"""

import hashlib
import statistics
import time
from pathlib import Path

import torch
import triton

from .._qk_mxfp8_schedule import ENCODER, PANELS, SCHEDULES, supports_panels
from ..kernels.mxfp8 import MXFP8Problem
from .winners import (
    load_runtime_winner,
    runtime_tuning_lock,
    runtime_winner_key,
    save_runtime_winner,
)

ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def compare(graph_a, graph_b, *, repeats=2, gap=4.0, guard=None):
    """Balance order and time drift. Return raw event times in microseconds."""
    if repeats < 1 or gap < 0:
        raise ValueError("invalid paired timing budget")
    graphs = {"A": graph_a, "B": graph_b}
    blocks = []
    pauses = []
    for order in ORDERS:
        if blocks:
            before = time.monotonic()
            time.sleep(gap)
            pauses.append(time.monotonic() - before)
        if guard:
            guard()
        samples = {"A": [], "B": []}
        for name in order:
            graph = graphs[name]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(1000 * start.elapsed_time(end) / repeats)
        blocks.append(samples)
    return {**summarize(blocks), "pauses_s": pauses}


def summarize(blocks):
    ratios = []
    times = {"A": [], "B": []}
    for _, samples in zip(ORDERS, blocks, strict=True):
        if any(len(samples[name]) != 4 for name in times):
            raise ValueError("expected four observations per arm and block")
        for name, series in times.items():
            series.extend(samples[name])
        ratios.append([a / b for a, b in zip(samples["A"], samples["B"], strict=True)])
    return {
        "orders": ORDERS,
        "blocks_us": blocks,
        "median_us": {k: statistics.median(t) for k, t in times.items()},
        "block_speedups": list(map(statistics.median, ratios)),
        "paired_speedup": statistics.median(x for block in ratios for x in block),
    }


def choose(trials):
    # Retain the seed unless every block improves. Never promote a numerical recipe.
    eligible = [
        (data["paired_speedup"], schedule)
        for schedule, data in trials.items()
        if schedule in range(1, len(SCHEDULES))
        and len(data["block_speedups"]) == len(ORDERS)
        and min(data["block_speedups"]) > 1.01
    ]
    return max(eligible, default=(1.0, 0))[1]


def _candidates(lengths, heads, kv_heads, width, budget, *, compact=False, causal=True):
    # The paired prologue and packed attention take the same schedule ID.
    # Keep the previous wide schedule as the second challenger when legal.
    supported = (lengths and min(lengths) >= 0
                 and supports_panels(heads, kv_heads, width, len(lengths), max(lengths), sum(lengths))
                 and (not compact or (kv_heads, width) == (2, 64)))
    if not supported:
        if not causal:
            raise ValueError("unsupported bidirectional packed square layout")
        order = (1, 2, 3)
    elif not causal and (kv_heads, width) == (8, 64):
        # Schedule 8 has the same kernel choices as 7 for this workload.
        order = (ENCODER, 6, 1)
    elif kv_heads == 2 and width == 64 and not compact:
        order = (PANELS, 1, 2)
    else:
        order = (PANELS, 6, 3 if lengths == (8192,) * 4 else 1)
    return order[:budget - 1]


def tune(*, lengths, heads, kv_heads, width, recipe, evaluate, root, budget=4, causal=True):
    """Explicit warmup of one packed self-attention bucket, with a checked seed.

    evaluate(i) must validate gradients against schedule 0 before returning a
    compare() result for schedule 0 vs i, on the current CUDA device. Pass
    each schedule to both square_prologue and projected_attention.
    """
    if budget not in range(2, 5):
        raise ValueError("budget must include the seed and 1 to 3 alternatives")
    if recipe not in ("mx_square_decoded", "mx_square_decoded_compact"):
        raise ValueError("tuning requires a fixed decoded square recipe")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("tune outside graph capture")
    lengths = tuple(lengths)
    candidates = _candidates(lengths, heads, kv_heads, width, budget,
                             compact=recipe == "mx_square_decoded_compact", causal=causal)
    source = hashlib.sha256()
    package = Path(__file__).resolve().parents[1]
    for path in sorted(
        [
            *package.glob("_qk_mxfp8*.py"),
            *package.glob("kernels/qk_mxfp8*.py"),
            package / "kernels/qk_prologue.py",
            package / "qk_prologue.py",
            package / "autotune/qk_prologue.py",
            package / "_qk_prologue_inductor.py",
            Path(__file__),
        ]
    ):
        source.update(path.read_bytes())
    signature = (
        tuple(lengths),
        heads,
        kv_heads,
        width,
        recipe,
        causal,
        budget,
        torch.__version__,
        torch.version.cuda,
        triton.__version__,
        source.hexdigest(),
    )
    variant = hashlib.sha256(repr(signature).encode()).hexdigest()[:24]
    key = runtime_winner_key(
        "mxfp8_projected_bwd",
        MXFP8Problem(sum(lengths), heads, width),
        variant=variant,
        kernel_revision=1,
    )

    def cached():
        return load_runtime_winner(
            key,
            lambda x: x["schedule"],
            root=root,
            rejection=lambda i: (
                None if type(i) is int and (i == 0 or i in candidates) else "schedule"
            ),
        )

    hit = cached()
    if hit is not None:
        return hit, {}
    with runtime_tuning_lock(key, root=root):
        hit = cached()
        if hit is not None:
            return hit, {}
        trials = {i: evaluate(i) for i in candidates}
        winner = choose(trials)
        save_runtime_winner(
            key,
            {"schedule": winner},
            config_id=SCHEDULES[winner],
            root=root,
            metadata={"comparisons": trials, "recipe": recipe},
        )
        return winner, trials
