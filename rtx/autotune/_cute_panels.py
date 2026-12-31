"""Preflight training tuner for packed CuTe attention."""

import hashlib
import time
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import torch

from .. import _mxfp8_cute as mx
from ..runtime import BoundedCache
from . import attention_plans
from .flash_attention import _profile, _revision

_HINTS = BoundedCache(128)


@lru_cache(maxsize=1)
def _sources():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(_revision("qk").encode())
    for f in (
        Path(__file__),
        root / "autotune/packed_profiles.py",
        root / "_mxfp8_cute.py",
        root / "kernels/mx_attention_cute.py",
        root / "_mxfp8_gain.py",
        root / "_mxfp8_flash_attention.py",
    ):
        digest.update(f.read_bytes())
    return digest.hexdigest()


def _opening(d, rotary, hk, causal, batch, bound, hq=8, ragged_stats=True):
    seed = mx.native_plan(
        d, rotary, hq=hq, hk=hk, causal=causal, batch=batch, bound=bound, ragged_stats=ragged_stats
    )
    normal = mx.native_plan(d, rotary, hq=hq, hk=hk, causal=causal)
    if seed.backward == 43:
        return (
            seed, seed._replace(backward=41), normal, seed._replace(backward=44),
            seed._replace(backward=42), seed._replace(backward=39),
            seed._replace(prepare=2), seed._replace(inverse=7 if rotary else 0),
        )
    if seed.backward == 29 and ragged_stats and batch > 64 and 0 < bound <= 1024:
        staged = seed._replace(prepare=4, backward=41, inverse=6 if rotary else 0)
        return (
            seed, staged, staged._replace(backward=43), staged._replace(backward=42), seed._replace(forward=8),
            seed._replace(forward=12), seed._replace(backward=11),
        )
    if seed.backward == 40:
        return (seed, normal, seed._replace(backward=31), seed._replace(inverse=int(rotary)),
                seed._replace(forward=8), seed._replace(forward=12), seed._replace(backward=8))
    if seed.backward == 33:
        return (
            seed, seed._replace(backward=32), seed._replace(backward=31), normal,
            seed._replace(forward=8), seed._replace(forward=12), seed._replace(backward=8),
        )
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
            seed._replace(
                backward=(28 if d == 128 else 27) if hq % (4 * hk) == 0 else (22 if d == 128 else 12)
            ),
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


def _neighbors(seed, d, rotary, allow_mixed, hk, causal, mode, hq=8):
    # D128 32-row-per-warp forward variants spill heavily. Keep them
    # available for diagnostics, outside normal search and screening.
    forward = (10, 11, 15, 17, 8, 1, 4) if d == 128 else (8, 9, 12, 10, 13, 11, 14, 15, 16, 7, 1)
    backward = (
        (16, 13, 11, 14, 15, 10, 9, 8, 12, 6, 7) if d == 128 else (12, 10, 18, 17, 6, 7, 9, 8, 11, 1, 3)
    )
    if hk == hq and not causal:
        backward = ((9, 30) if d == 128 else (31, 32, 8, 29)) + backward
    if mode:
        # Direct per-score loads remain legal for both gain policies.
        forward = (22 if d == 128 else 23, *forward)
    if causal:
        forward = ((18, 20) if d == 128 else (19, 18, 21)) + forward
        backward = ((24, 22) if d == 128 else (23, 21)) + backward
    if hq % (4 * hk) == 0:
        backward = ((20, 26, 28) if d == 128 else (19, 25, 27)) + backward
    if hq % (2 * hk) == 0:
        backward = (37 if d == 128 else 36, *backward)
    # Keep the slower persistent and register-limited trials in the deep
    # search. Every entry is a real compiled schedule in the shared table.
    forward += (24, 13) if d == 128 else (25, 26, 27)
    backward += (35, 38) if d == 128 else (34,)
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


def candidates(rotary, d=64, allow_mixed=False, *, hk=8, hq=8, causal=False, batch=1, bound=0, mode=0, cross=False):
    opening = _opening(d, rotary, hk, causal, batch, bound, hq, not (cross or mode))
    # Offer the coupled packing, statistics and inverse schedules on other
    # compatible batches without changing their default.
    extra = ()
    if d == 64 and hk == hq and not (causal or cross or mode) and 0 < bound <= 1024:
        extra = tuple(
            mx.Plan(2, 9, 4, backward, inverse)
            for backward in (41, 42, 43, 44)
            for inverse in ((6, 7) if rotary else (0,))
        )
    return tuple(
        dict.fromkeys(
            [
                mx.CONTROL,
                *opening,
                *extra,
                *(
                    plan
                    for seed in opening
                    for plan in _neighbors(seed, d, rotary, allow_mixed, hk, causal, mode, hq)
                ),
            ]
        )
    )


def _distinct_trials(order, plans, full_d128, batch=4, *, pack_active=True, staged=True):
    # Full D128 panels legalize plan 30 to direct loads. Keep the first
    # occurrence so the remaining budget goes to a different kernel.
    seen = set()
    for i in order:
        plan = plans[i]
        if full_d128 and plan.backward == 30:
            plan = plan._replace(backward=9)
        # Ragged batches, cross attention and gain correction use the
        # previous stats loader even if the seed requests staged copies.
        if not staged and plan.backward == 40:
            plan = plan._replace(backward=29)
        if not staged and plan.backward == 33:
            plan = plan._replace(backward=32)
        if batch % 3 and plan.backward == 32:
            plan = plan._replace(backward=31)
        if batch % 4 and plan.forward in (20, 21):
            # launch() converts four-sequence grids to the single-sequence raster.
            plan = plan._replace(forward=plan.forward - 2)
        if not pack_active:
            plan = plan._replace(pack=0)
        if plan not in seen:
            seen.add(plan)
            yield i


def _quick_order(plans, d, causal, hint):
    # Probe the highest-value independent axes before a cold backend switch.
    seed = plans[1] if plans[0] == mx.CONTROL else plans[0]
    raster = seed._replace(forward=19 if d == 64 else 18)
    alternative = seed._replace(forward=8 if d == 64 else 11)
    priority = [
        hint,
        seed,
        seed._replace(backward=41) if seed.backward == 43 else None,
        # Probe grouped dK/dV before two raster misses can stop a GQA
        # search. The membership check below excludes unsupported groups.
        seed._replace(backward=20) if causal and d == 128 else None,
        seed._replace(backward=37 if d == 128 else 36),
        raster if causal else alternative,
        seed._replace(backward=21 if d == 64 else 22) if causal else plans[2],
        alternative,
        *(p for p in plans[1:] if p != mx.CONTROL),
        mx.CONTROL,
    ]
    indices = {plan: i for i, plan in enumerate(plans)}
    return dict.fromkeys([0, *(indices[p] for p in priority if p in indices)])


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
    staged=True,
    cross=False,
    hint=None,
    hq=8,
):
    start = time.monotonic()
    if policy.max_trials < 2:
        return 0, {}

    quick = policy.max_trials <= 8 and policy.cache_behavior == "reuse" and not allow_mixed
    stopped = False
    workspace = attention_plans.TrialWorkspace()

    def measure(indices):
        nonlocal stopped
        misses = 0
        # Complete the full profile for a challenger before admitting the
        # next one. Cold JIT on a later trial cannot strand every profile.
        results = {}
        for index in indices:
            seconds = policy.max_seconds - (time.monotonic() - start)
            if seconds <= 0:
                break
            _, trial = attention_plans.measure(
                examples, (0, index), replace(policy, max_seconds=seconds), workspace=workspace
            )
            results.update(trial)
            if quick and index in trial:
                misses = 0 if attention_plans._score(trial[index], policy.finalist_margin) else misses + 1
                if misses >= 2:
                    stopped = True
                    break
        return results

    def best():
        scored = [
            (attention_plans._score(rows, policy.finalist_margin) or 0.0, -i) for i, rows in results.items()
        ]
        return -max([(1.0, 0), *scored])[1]

    def distinct(order):
        return _distinct_trials(order, plans, full_d128, batch, pack_active=pack_active, staged=staged)

    # A tie, failed validation or timeout preserves public dispatch.
    if quick:
        order = _quick_order(plans, d, causal, hint)
        if batch > 64 and rotary and plans[0].backward not in (41, 43):
            paired = plans[0]._replace(inverse=2)
            if paired in plans:
                order = (0, plans.index(paired), *order)
    else:
        # Wider layouts have no Triton control. Counting a missing control
        # would accidentally promote the first neighbor to an opening seed.
        seeds = {mx.CONTROL, *_opening(d, rotary, hk, causal, batch, bound, hq, not (cross or mode))}
        order = (i for i, plan in enumerate(plans) if i == 0 or plan in seeds)
    opening = tuple(distinct(order))[: policy.max_trials]
    results = measure(opening[1:])
    remaining = policy.max_trials - len(opening)
    if not stopped and remaining > 0 and time.monotonic() - start < policy.max_seconds:
        anchor = plans[best()]
        if anchor == mx.CONTROL:
            anchor = plans[1] if plans[0] == mx.CONTROL else plans[0]
        indices = {p: i for i, p in enumerate(plans)}
        neighbors = _neighbors(anchor, d, rotary, allow_mixed, hk, causal, mode, hq)
        # Only one-hop neighbors of the original seeds are registered.
        order = (*opening, *(indices[p] for p in neighbors if p in indices), *range(len(plans)))
        trials = distinct(order)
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
    cu_k=None,
    bound_k=0,
    causal=False,
    tables=(),
    eps=1.0e-6,
    workload_samples=None,
    tuning_policy=None,
    autotune_cache_dir=None,
    cache_only=False,
    allow_mixed=False,
    window=(-1, -1),
):
    """Prepare a private fixed-policy training plan before compilation.

    Compare complete schedules to public dispatch.
    Set allow_mixed=True to include partial replacements.
    Pass host length vectors to represent repeated packs of the same shape.
    With no profile the live offsets are evaluated without persisting their winner.
    """
    # The kernel module selects the SM120 target before CuTe initializes.
    import cutlass

    if torch.compiler.is_compiling() or not torch.is_grad_enabled():
        raise RuntimeError("prepare training plans eagerly with gradients enabled")
    if type(cache_only) is not bool or type(allow_mixed) is not bool:
        raise TypeError("cache_only and allow_mixed must be bool")
    if q.ndim != 3 or bound is None:
        raise ValueError("expected packed [T,H,D] inputs and a host length bound")
    t, h, d = q.shape
    batch = cu.numel() - 1
    cross = cu_k is not None
    if k.ndim != 3 or k.size(1) < 1:
        raise ValueError("expected packed K")
    hk = k.size(1)
    native_only = window != (-1, -1) or batch > 64 or h != 8 or hk not in (2, 8)
    if (cross or native_only) and allow_mixed:
        raise ValueError("mixed schedules require 8:8 or 8:2 self-attention")
    # Admit two- and four-head CTAs only within one KV head.
    limit = max(bound, bound_k)
    plans = candidates(
        bool(tables), d, allow_mixed, hk=hk, hq=h, causal=causal, batch=batch, bound=limit, mode=mode, cross=cross
    )
    cu, _ = mx._validate(q, k, v, cu, bound, mode, causal, tables, eps, plans[1], cu_k, bound_k)
    if window != (-1, -1):
        seed = mx.native_plan(d, bool(tables), hq=h, hk=hk, causal=causal, batch=batch,
                              bound=limit, window=window)
        neighbors = _neighbors(seed, d, bool(tables), False, hk, causal, mode, h)
        plans = tuple(dict.fromkeys((seed, *plans[1:], *neighbors)))
    elif native_only:
        plans = plans[1:]
    elif not cross:
        plans = (plans[1], plans[0], *plans[2:])
    if not q.is_cuda:
        raise ValueError("tuning requires SM120 CUDA tensors")
    mx._check_arch(q.device)
    profile = _profile(workload_samples, True, t, k.size(0), batch, bound, bound_k if cross else bound)
    if not cross and profile and any(a != b for a, b in profile):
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
    from .packed_profiles import histogram

    identity = histogram(profile, paired=True) if batch > 64 else profile
    context = (
        layout,
        bound_k,
        batch,
        bound,
        mode,
        causal,
        eps,
        plans,
        identity,
        cutlass.__version__,
        tuple(c.options() for c in mx.COMPILERS),
        allow_mixed,
        window,
    )

    # Nearby distributions share only the opening suggestion. Qualify it
    # again on all samples before publishing an exact-profile winner.
    hint_key = None
    if profile:
        work = sum(n * m for a, b in profile for n, m in zip(a, b)) // (t * len(profile) * 256)
        hint_key = (q.device.index, layout, batch, bound, bound_k, mode, causal, eps, allow_mixed, work, window)

    def evaluate():
        gen = torch.Generator(device=q.device).manual_seed(7321)
        dy = torch.randn(q.shape, device=q.device, dtype=q.dtype, generator=gen)
        params = tuple(x.detach().requires_grad_(i < 5) for i, x in enumerate(inputs))
        leaves = params[:5]

        def example(sample):
            def offsets_for(row):
                return torch.tensor(list(accumulate(row, initial=0)), device=q.device, dtype=torch.int32)

            offsets = cu if sample is None else offsets_for(sample[0])
            memory = cu_k if sample is None or not cross else offsets_for(sample[1])

            def run(i):
                if cross and tables:
                    # The projected path accepts separate rotary tables. The
                    # ordinary projection-free helper has no cross RoPE ABI.
                    y = mx._apply(*params[:3], offsets, bound, mode, causal, eps,
                                  tuple(plans[i]), memory, bound_k, *params[3:], window=window)
                    return (y.detach(), *torch.autograd.grad(y, leaves, dy))
                y = mx.attention(
                    *params[:3],
                    offsets,
                    bound,
                    mode=mode,
                    causal=causal,
                    tables=params[3:],
                    eps=eps,
                    plan=plans[i],
                    cu_k=memory,
                    window=window,
                    bound_k=bound_k,
                )
                return (y.detach(), *torch.autograd.grad(y, leaves, dy))

            return run

        counts = Counter((tuple(a), tuple(b)) for a, b in profile) if profile else {None: 1}
        return _search(
            [(n, example(a)) for a, n in counts.items()],
            plans,
            policy,
            d,
            bool(tables),
            allow_mixed,
            hk,
            causal,
            batch,
            limit,
            mode,
            hq=h,
            pack_active=pack_active,
            cross=cross,
            staged=window == (-1, -1) and not cross and mode == 0 and t == batch * bound,
            hint=_HINTS.peek(hint_key) if hint_key else None,
            full_d128=not cross and d == 128 and t == batch * bound and bound % 128 == 0,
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
            profile=identity,
        )
    if index and hint_key:
        _HINTS[hint_key] = plans[index]
    return plans[index]


def tune_mxfp8_flash_attention(
    q,
    k,
    v,
    *,
    cu_seqlens_q,
    max_seqlen_q,
    cu_seqlens_k=None,
    max_seqlen_k=None,
    causal=False,
    window_size=(-1, -1),
    workload_samples=None,
    tuning_policy=None,
    autotune_cache_dir=None,
    cache_only=False,
):
    """Prepare a full training plan for rtx.mxfp8_flash_attention.

    Use the default score scale. For independent offsets pass samples as
    (query_lengths, memory_lengths) pairs. Prepare eagerly
    before compilation or capture. Host length samples enable persistence.
    Repetitions increase the weight of a sample. A cache-only miss returns
    the default schedule for the layout.
    """
    from .._mxfp8_flash_attention import MXFP8FlashAttentionPlan, _signature
    from ..attention import _max_length, _window

    causal, window = _window(window_size, causal)

    if cu_seqlens_q is None or max_seqlen_q is None or q.ndim != 3:
        raise ValueError("expected packed [T,H,D] inputs and a host length bound")
    bound = _max_length(max_seqlen_q, q.size(0), cu_seqlens_q.numel() - 1, True, "max_seqlen_q")
    if max_seqlen_q > 8192:
        raise ValueError("maximum length exceeds 8192")
    if (cu_seqlens_k is None) != (max_seqlen_k is None):
        raise ValueError("supply both memory offsets and maximum length")
    if cu_seqlens_k is cu_seqlens_q and max_seqlen_k == max_seqlen_q:
        cu_seqlens_k = max_seqlen_k = None
    bound_k = 0
    if cu_seqlens_k is not None:
        bound_k = _max_length(max_seqlen_k, k.size(0), cu_seqlens_q.numel() - 1, True, "max_seqlen_k")
        if max_seqlen_k > 8192:
            raise ValueError("maximum length exceeds 8192")
    schedule = tune(
        q,
        k,
        v,
        cu_seqlens_q,
        bound,
        cu_k=cu_seqlens_k,
        bound_k=bound_k,
        causal=causal,
        window=window,
        workload_samples=workload_samples,
        tuning_policy=tuning_policy,
        autotune_cache_dir=autotune_cache_dir,
        cache_only=cache_only,
    )
    signature = _signature(q, k, v, cu_seqlens_q.numel() - 1, max_seqlen_q, causal, max_seqlen_k, window)
    return MXFP8FlashAttentionPlan(signature, tuple(schedule))
