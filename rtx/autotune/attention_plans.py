"""Bounded attention search. All captures and persistence stay outside compiled graphs."""
import hashlib
import math
import time
from dataclasses import dataclass

import torch
import triton

from ..kernels.mxfp8 import MXFP8Problem
from .effort import AutotunePolicy
from .mxfp8_attention import compare
from .winners import load_runtime_winner, runtime_tuning_lock, runtime_winner_key, save_runtime_winner


def effort(policy, backward):
    if policy is None:
        policy = AutotunePolicy.preset("quick", calls_per_sample=2)
    if not isinstance(policy, AutotunePolicy):
        raise TypeError("tuning_policy must be an AutotunePolicy")
    return policy.for_pass(backward)


@dataclass
class TrialWorkspace:
    """Private to one serial search on one device. Never cache across searches."""

    stream: torch.cuda.Stream | None = None
    baseline: torch.cuda.CUDAGraph | None = None
    challenger: torch.cuda.CUDAGraph | None = None


def _capture(run, plan, warmup, previous=None):
    for _ in range(max(1, warmup)):
        run(plan)
    graph = torch.cuda.CUDAGraph()
    # As in the Q/K prologue tuner, keep the allocator cache intact while
    # other trial graphs are live. torch.cuda.graph clears it at every entry.
    torch.cuda.current_stream().synchronize()
    # Keep the retired owner alive through capture_end. A bare pool ID is
    # invalid once its last graph is released. Never replay the old graph
    # after lending its memory to the next trial on this stream.
    graph.capture_begin(pool=None if previous is None else previous.pool(), capture_error_mode="thread_local")
    try:
        values = run(plan)
    finally:
        graph.capture_end()
    graph.replay()
    # A cold deadline can expire after the seed, before any comparison
    # synchronizes. Finish this replay before retiring its graph or inputs.
    torch.cuda.current_stream().synchronize()
    return graph, values


def _errors(reference, actual, tolerance):
    # One host synchronization for all tensors. A nonfinite comparison cannot win.
    checks = []
    for a, b in zip(reference, actual, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            return None
        delta = (a.float() - b.float()).norm()
        checks.append(delta / a.float().norm().clamp_min(1.e-10))
    errors = torch.stack(checks).tolist()
    return errors if all(0 <= e <= tolerance for e in errors) else None


def _score(rows, margin):
    """Weight by absolute time saved over a frequency-weighted stream of packs."""
    a = b = 0.
    for row in rows:
        timing = row["timing"]
        base, other = (timing["median_us"][arm] for arm in "AB")
        if not (0 < base < math.inf and 0 < other < math.inf):
            return None
        blocks = timing["block_speedups"]
        if len(blocks) != 4 or not all(0 < value < math.inf for value in blocks):
            return None
        if other > 1.03 * base:
            return None
        a += base * row["weight"]
        b += other * row["weight"]
    if not b or b >= (1 - max(.02, margin)) * a:
        return None
    # A lucky ordering or one noisy block cannot promote a schedule.
    for i in range(4):
        gain = sum(row["weight"] * row["timing"]["median_us"]["A"] *
                   (1 - 1 / row["timing"]["block_speedups"][i]) for row in rows)
        if gain <= .01 * a:
            return None
    return a / b


def measure(examples, choices, policy, tolerance=.005, *, workspace=None, baseline=0):
    """Each example is (frequency, callable). Use separate pools for the two arms."""
    started = time.monotonic()
    results = {}
    if workspace is None:
        workspace = TrialWorkspace()
    if workspace.stream is None:
        workspace.stream = torch.cuda.Stream()
    stream = workspace.stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for weight, run in examples:
            if time.monotonic() - started >= policy.max_seconds:
                break
            seed, reference = _capture(run, baseline, policy.warmup, workspace.baseline)
            workspace.baseline = seed
            for plan in choices[1:policy.max_trials]:
                if time.monotonic() - started >= policy.max_seconds:
                    break
                if plan in results and results[plan] is None:
                    continue
                graph, actual = _capture(run, plan, policy.warmup, workspace.challenger)
                workspace.challenger = graph
                errors = _errors(reference, actual, tolerance)
                if errors is None:
                    results[plan] = None
                else:
                    timing = compare(seed, graph, repeats=policy.calls_per_sample, gap=0.)
                    results.setdefault(plan, []).append(dict(weight=weight, timing=timing, errors=errors))
                del graph, actual
            del seed, reference
    completed = {i: rows for i, rows in results.items() if rows and len(rows) == len(examples)}
    return best_plan(completed, policy.finalist_margin, baseline), completed


def best_plan(completed, margin, baseline):
    """Apply the same promotion rule to one or more completed batches of trials."""
    eligible = []
    for plan, rows in completed.items():
        score = _score(rows, margin)
        if score is not None:
            eligible.append((score, plan))
    return max(eligible, default=(1., baseline))[1]


def select(family, geometry, context, revision, choices, policy, root, evaluate, *,
           cache_only=False, profile=None, require_cached=False, valid_plan=None, shortlist=None):
    """A miss with no comparable results never publishes a winner."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm attention before CUDA graph capture")
    identity = (context, revision, torch.__version__, torch.version.cuda, triton.__version__,
                policy.max_trials, policy.max_seconds, policy.finalist_margin,
                policy.warmup, policy.calls_per_sample)
    variant = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
    key = runtime_winner_key(family, MXFP8Problem(*geometry), variant=variant, kernel_revision=2)

    def reject(index):
        legal = type(index) is int and (index in choices if valid_plan is None else valid_plan(index))
        return None if legal else "plan"

    def collect(winner, results):
        if shortlist is None or winner is None:
            return winner
        ranked = []
        if isinstance(results, dict):
            for index, rows in results.items():
                try:
                    index = int(index)
                    if not rows or index == winner or reject(index):
                        continue
                    cost = sum(r["weight"] * r["timing"]["median_us"]["B"] for r in rows)
                    if 0 < cost < math.inf:
                        ranked.append((cost, index))
                except (TypeError, KeyError, ValueError, IndexError, OverflowError):
                    continue
        shortlist.extend(index for _, index in sorted(ranked)[:2])
        return winner

    def cached():
        evidence = {}
        value = load_runtime_winner(
            key, lambda obj: obj["plan"] if profile is None or obj.get("profile") == profile else None,
            root=root, rejection=reject, **({"metadata_out": evidence} if shortlist is not None else {}),
        )
        return collect(value, evidence.get("trials")) if policy.cache_behavior == "reuse" else value

    hit = cached()
    if require_cached and hit is None:
        raise RuntimeError(f"RTX {family} requires a cached winner for geometry={geometry}, variant={variant}")
    if cache_only or require_cached:
        return hit if hit is not None else 0
    if policy.cache_behavior == "reuse" and hit is not None:
        return hit
    if (len(choices) == 1 and valid_plan is None) or policy.max_trials < 2:
        return 0
    with runtime_tuning_lock(key, root=root):
        if policy.cache_behavior == "reuse":
            hit = cached()
            if hit is not None:
                return hit
        winner, results, *extra = evaluate()
        if reject(winner):
            raise ValueError("tuner returned an invalid plan")
        if results:
            save_runtime_winner(key, {"plan": winner, "profile": profile}, root=root,
                                config_id=str(winner), metadata={"trials": results, **(extra[0] if extra else {})})
        return collect(winner, results)
