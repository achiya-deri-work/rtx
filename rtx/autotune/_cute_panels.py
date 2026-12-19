"""Preflight training tuner for packed CuTe self-attention."""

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


def candidates(rotary, d=64, allow_mixed=False, *, hk=8, causal=False, batch=1, bound=0, mode=0):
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


def _distinct_trials(order, plans, full_d128, batch=4, *, pack_active=True):
    # Full D128 panels legalize plan 30 to direct loads. Keep the first
    # occurrence so the remaining budget goes to a different kernel.
    seen = set()
    for i in order:
        plan = plans[i]
        if full_d128 and plan.backward == 30:
            plan = plan._replace(backward=9)
        if batch % 4 and plan.forward in (20, 21):
            # launch() converts four-sequence grids to the single-sequence raster.
            plan = plan._replace(forward=plan.forward - 2)
        if not pack_active:
            plan = plan._replace(pack=0)
        if plan not in seen:
            seen.add(plan)
            yield i


def _search(
    examples,
    plans,
    policy,
    d,
    rotary,
    allow_mixed,
    hk,
    causal,
    batch,
    bound,
    mode,
    full_d128,
    *,
    pack_active=True,
):
    start = time.monotonic()
    if policy.max_trials < 2:
        return 0, {}

    def measure(indices):
        # Complete the full profile for a challenger before admitting the
        # next one. Cold JIT on a later trial cannot strand every profile.
        results = {}
        for index in indices:
            seconds = policy.max_seconds - (time.monotonic() - start)
            if seconds <= 0:
                break
            _, trial = attention_plans.measure(examples, (0, index), replace(policy, max_seconds=seconds))
            results.update(trial)
        return results

    def best():
        scored = [
            (attention_plans._score(rows, policy.finalist_margin) or 0.0, -i) for i, rows in results.items()
        ]
        return -max([(1.0, 0), *scored])[1]

    # Index zero is always the public default. Triton is a challenger,
    # so a tie, failed validation or timeout preserves native CuTe.
    count = 1 + len(_opening(d, rotary, hk, causal, batch, bound))
    opening = tuple(_distinct_trials(range(count), plans, full_d128, batch, pack_active=pack_active))[
        : policy.max_trials
    ]
    results = measure(opening[1:])
    remaining = policy.max_trials - len(opening)
    if remaining > 0 and time.monotonic() - start < policy.max_seconds:
        anchor = plans[best()]
        if anchor == mx.CONTROL:
            anchor = plans[0]
        indices = {p: i for i, p in enumerate(plans)}
        neighbors = _neighbors(anchor, d, rotary, allow_mixed, hk, causal, mode)
        order = (*opening, *(indices[p] for p in neighbors), *range(len(plans)))
        trials = _distinct_trials(order, plans, full_d128, batch, pack_active=pack_active)
        extra = [i for i in trials if i not in opening][:remaining]
        results.update(measure(extra))
    winner = best()
    # Save IDs and the actual command-line options. A cache hit must
    # still be explainable after experiments change the schedule tables.
    for i, rows in results.items():
        rows[0]["baseline_indices"] = tuple(plans[0])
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
    mode=0,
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

    Compare complete schedules to the native CuTe default.
    Set allow_mixed=True to include partial replacements.
    Pass host length vectors to represent repeated packs of the same shape.
    With no profile the live offsets are evaluated without persisting their winner.
    """
    if torch.compiler.is_compiling() or not torch.is_grad_enabled():
        raise RuntimeError("prepare training plans eagerly with gradients enabled")
    if type(cache_only) is not bool or type(allow_mixed) is not bool:
        raise TypeError("cache_only and allow_mixed must be bool")
    if q.ndim != 3 or bound is None:
        raise ValueError("expected packed [T,H,D] inputs and a host length bound")
    cu, _ = mx._validate(q, k, v, cu, bound, mode, causal, tables, eps, mx.CONTROL)
    if not q.is_cuda:
        raise ValueError("tuning requires SM120 CUDA tensors")
    mx._check_arch(q.device)
    t, h, d = q.shape
    batch = cu.numel() - 1
    plans = candidates(
        bool(tables), d, allow_mixed, hk=k.size(1), causal=causal, batch=batch, bound=bound, mode=mode
    )
    plans = (plans[1], plans[0], *plans[2:])
    profile = _profile(workload_samples, True, t, t, batch, bound, bound)
    if profile and any(a != b for a, b in profile):
        raise ValueError("expected self-attention length profiles")
    if profile:
        # Only whole sample order is immaterial. Slot order and counts matter.
        profile.sort()
    policy = attention_plans.effort(tuning_policy, True)
    choices = tuple(range(len(plans)))
    inputs = (q, k, v, *tables)
    layout = tuple((tuple(x.shape), tuple(x.stride()), x.data_ptr() % 16) for x in inputs)
    pack_tables = (*tables[:1], *tables[2:])  # affine and rotary tables use vector loads
    pack_active = any(mx._can_pack(x, pack_tables) for x in (q, k)) or mx._can_pack(v)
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
            pack_active=pack_active,
            full_d128=d == 128 and t == batch * bound and bound % 128 == 0,
        )

    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare plans before graph capture")
        if profile is None:
            return plans[0 if cache_only else evaluate()[0]]
        index = attention_plans.select(
            "mxfp8_cute_panels",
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


def tune_mxfp8_flash_attention(
    q,
    k,
    v,
    *,
    cu_seqlens_q,
    max_seqlen_q,
    causal=False,
    workload_samples=None,
    tuning_policy=None,
    autotune_cache_dir=None,
    cache_only=False,
):
    """Prepare a full training plan for rtx.mxfp8_flash_attention.

    Use shared packed offsets and the default score scale. Prepare eagerly
    before compilation or capture. Host length samples enable persistence.
    Repetitions increase the weight of a sample. A cache-only miss returns
    the native CuTe schedule.
    """
    from .._mxfp8_flash_attention import MXFP8FlashAttentionPlan, _signature
    from ..attention import _max_length

    if cu_seqlens_q is None or max_seqlen_q is None or q.ndim != 3:
        raise ValueError("expected packed [T,H,D] inputs and a host length bound")
    bound = _max_length(max_seqlen_q, q.size(0), cu_seqlens_q.numel() - 1, True, "max_seqlen_q")
    if max_seqlen_q > 8192:
        raise ValueError("maximum length exceeds 8192")
    schedule = tune(
        q,
        k,
        v,
        cu_seqlens_q,
        bound,
        causal=causal,
        workload_samples=workload_samples,
        tuning_policy=tuning_policy,
        autotune_cache_dir=autotune_cache_dir,
        cache_only=cache_only,
    )
    signature = _signature(q, k, v, cu_seqlens_q.numel() - 1, max_seqlen_q, causal)
    return MXFP8FlashAttentionPlan(signature, tuple(schedule))
