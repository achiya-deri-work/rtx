"""Explicit private training tuner for packed gain and uncorrected MXFP8."""

import hashlib
import time
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import cutlass
import torch

from .. import _mxfp8_cute as mx
from . import attention_plans
from .flash_attention import _profile, _revision


@lru_cache(maxsize=1)
def _sources():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(_revision("qk").encode())
    for f in (
        Path(__file__),
        root / "_mxfp8_cute.py",
        root / "kernels/mx_attention_cute.py",
        root / "_mxfp8_gain.py",
        root / "_mxfp8_flash_attention.py",
    ):
        digest.update(f.read_bytes())
    return digest.hexdigest()


def _opening(d, rotary, hk, causal, batch, bound):
    seed = mx.native_plan(d, rotary, hk=hk, causal=causal, batch=batch, bound=bound)
    normal = mx.native_plan(d, rotary, hk=hk, causal=causal)
    if seed != normal:
        # For short causal MHA128 the seed already uses raster 4.
        # Compare the other forward order without changing backward.
        alternate = seed._replace(backward=24 if d == 128 else 23)
        if alternate == seed:
            alternate = seed._replace(forward=18)
        return (
            seed,
            normal,
            seed._replace(forward=11 if d == 128 else 12),
            alternate,
            seed._replace(backward=(28 if d == 128 else 27) if hk == 2 else (22 if d == 128 else 12)),
        )
    # Start with a width-specific baseline and isolate compiler changes
    # before spending the remaining budget around a measured winner.
    if d == 128:
        return (
            seed,
            seed._replace(backward=10),
            seed._replace(forward=11),
            seed._replace(backward=13),
            seed._replace(forward=10),
        )
    return (
        seed,
        seed._replace(forward=8),
        seed._replace(forward=12),
        seed._replace(backward=11),
        seed._replace(forward=16),
    )


def _neighbors(seed, d, rotary, allow_mixed, hk, causal, mode):
    # D128 32-row-per-warp forward variants spill heavily. Keep them
    # available for diagnostics, outside normal search and screening.
    forward = (10, 11, 15, 17, 8, 1, 4) if d == 128 else (8, 9, 12, 10, 13, 11, 14, 15, 16, 7, 1)
    backward = (
        (16, 13, 11, 14, 15, 10, 9, 8, 12, 6, 7) if d == 128 else (12, 10, 18, 17, 6, 7, 9, 8, 11, 1, 3)
    )
    if hk == 8 and not causal:
        backward = ((9, 30) if d == 128 else (8, 29)) + backward
    if mode:
        # Direct per-score loads remain legal for both gain policies.
        forward = (22 if d == 128 else 23, *forward)
    if causal:
        forward = ((18, 20) if d == 128 else (19, 18, 21)) + forward
        backward = ((24, 22) if d == 128 else (23, 21)) + backward
    if hk == 2:
        backward = ((20, 26, 28) if d == 128 else (19, 25, 27)) + backward
    axes = {"backward": backward, "forward": forward, "prepare": (4, 5, 2), "pack": (5, 4, 2, 1)}
    if rotary:
        axes["inverse"] = (4, 2, 3, 5, 1)
    for i in range(max(map(len, axes.values()))):
        for name, values in axes.items():
            if i < len(values) and values[i] != getattr(seed, name):
                yield seed._replace(**{name: values[i]})
        if i == 0 and allow_mixed:
            yield mx.CONTROL._replace(backward=seed.backward)
            yield seed._replace(forward=0)
            yield mx.CONTROL._replace(forward=seed.forward)


def candidates(rotary, d=64, allow_mixed=False, *, hk=8, causal=False, batch=1, bound=0, mode=1):
    opening = _opening(d, rotary, hk, causal, batch, bound)
    return tuple(
        dict.fromkeys(
            [
                mx.CONTROL,
                *opening,
                *(
                    plan
                    for seed in opening
                    for plan in _neighbors(seed, d, rotary, allow_mixed, hk, causal, mode)
                ),
            ]
        )
    )


def _distinct_trials(order, plans, full_d128):
    # Full D128 panels legalize plan 30 to direct loads. Keep the first
    # occurrence so the remaining budget goes to a different kernel.
    seen = set()
    for i in order:
        plan = plans[i]
        if full_d128 and plan.backward == 30:
            plan = plan._replace(backward=9)
        if plan not in seen:
            seen.add(plan)
            yield i


def _search(examples, plans, policy, d, rotary, allow_mixed, hk, causal, batch, bound, mode, full_d128):
    start = time.monotonic()
    opening = tuple(range(min(1 + len(_opening(d, rotary, hk, causal, batch, bound)), policy.max_trials)))
    winner, results = attention_plans.measure(examples, opening, policy)
    remaining = policy.max_trials - len(opening)
    seconds = policy.max_seconds - (time.monotonic() - start)
    if remaining > 0 and seconds > 0:
        # Search only measured complete calls. A stage win can be lost
        # when the neighboring kernels and the gradient reductions run.
        anchor = plans[winner or 1]
        order = dict.fromkeys(
            [
                *(plans.index(p) for p in _neighbors(anchor, d, rotary, allow_mixed, hk, causal, mode)),
                *range(len(plans)),
            ]
        )
        trials = _distinct_trials((*opening, *order), plans, full_d128)
        extra = [i for i in trials if i not in opening][:remaining]
        if extra:
            _, trials = attention_plans.measure(examples, (0, *extra), replace(policy, max_seconds=seconds))
            results.update(trials)
    scores = [
        (attention_plans._score(rows, policy.finalist_margin) or 0.0, -i) for i, rows in results.items()
    ]
    winner = -max([(1.0, 0), *scores])[1]
    # Save IDs and the actual command-line options. A cache hit must
    # still be explainable after experiments change the schedule tables.
    for i, rows in results.items():
        rows[0]["schedule"] = mx.describe(plans[i])
        rows[0]["indices"] = tuple(plans[i])
    return winner, results


def tune(
    q,
    k,
    v,
    cu,
    bound,
    *,
    mode=1,
    causal=False,
    tables=(),
    eps=1.0e-6,
    workload_samples=None,
    tuning_policy=None,
    autotune_cache_dir=None,
    cache_only=False,
    allow_mixed=False,
):
    """Prepare a private fixed-policy training plan before compilation.

    By default compare complete CuTe schedules to the all-Triton control.
    Set allow_mixed=True to include partial replacements.
    Pass host length vectors to represent repeated packs of the same shape.
    With no profile the live offsets are evaluated without persisting their winner.
    """
    if torch.compiler.is_compiling() or not torch.is_grad_enabled():
        raise RuntimeError("prepare training plans eagerly with gradients enabled")
    cu, _ = mx._validate(q, k, v, cu, bound, mode, causal, tables, eps, mx.CONTROL)
    if not q.is_cuda:
        raise ValueError("tuning requires SM120 CUDA tensors")
    t, h, d = q.shape
    batch = cu.numel() - 1
    plans = candidates(
        bool(tables), d, allow_mixed, hk=k.size(1), causal=causal, batch=batch, bound=bound, mode=mode
    )
    profile = _profile(workload_samples, True, t, t, batch, bound, bound)
    if profile and any(a != b for a, b in profile):
        raise ValueError("expected self-attention length profiles")
    policy = attention_plans.effort(tuning_policy, True)
    choices = tuple(range(len(plans)))
    inputs = (q, k, v, *tables)
    layout = tuple((tuple(x.shape), tuple(x.stride()), x.data_ptr() % 16) for x in inputs)
    context = (
        layout,
        batch,
        bound,
        mode,
        causal,
        eps,
        plans,
        profile,
        cutlass.__version__,
        tuple(c.options() for c in mx.COMPILERS),
        allow_mixed,
    )

    def evaluate():
        gen = torch.Generator(device=q.device).manual_seed(7321)
        dy = torch.randn(q.shape, device=q.device, dtype=q.dtype, generator=gen)
        params = tuple(x.detach().requires_grad_(i < 5) for i, x in enumerate(inputs))
        leaves = params[:5]

        def example(lengths):
            offsets = (
                cu
                if lengths is None
                else torch.tensor(list(accumulate(lengths, initial=0)), device=q.device, dtype=torch.int32)
            )

            def run(i):
                y = mx.attention(
                    *params[:3],
                    offsets,
                    bound,
                    mode=mode,
                    causal=causal,
                    tables=params[3:],
                    eps=eps,
                    plan=plans[i],
                )
                return (y.detach(), *torch.autograd.grad(y, leaves, dy))

            return run

        counts = Counter(tuple(a) for a, _ in profile) if profile else {None: 1}
        return _search(
            [(n, example(a)) for a, n in counts.items()],
            plans,
            policy,
            d,
            bool(tables),
            allow_mixed,
            k.size(1),
            causal,
            batch,
            bound,
            mode,
            full_d128=d == 128 and t == batch * bound and bound % 128 == 0,
        )

    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare plans before graph capture")
        if profile is None:
            return plans[0 if cache_only else evaluate()[0]]
        index = attention_plans.select(
            "study_cute_panels",
            (t * h, k.size(1), d),
            context,
            _sources(),
            choices,
            policy,
            autotune_cache_dir,
            evaluate,
            cache_only=cache_only,
            profile=profile,
        )
    return plans[index]
