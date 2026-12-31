"""Bounded CuTe mainloop trials on a selected projected-attention plan."""

import time
from dataclasses import replace
from itertools import zip_longest

from .._attention_projection import BACKWARD_STRIDE, CORE_STRIDE, PANEL_STRIDE
from .._qk_mxfp8_schedule import PLANS
from ..self_attention import _core_axes
from . import attention_plans


def _proposals(args, mask, base):
    """Interleave independent axes. Keep projection, scratch and arithmetic pinned."""
    panel = base % PANEL_STRIDE
    forward, backward = _core_axes(args, mask, panel)
    if not forward:
        return ()
    from .._mxfp8_cute import native_plan
    from ..attention import _window

    tensors, cu, bound, d, causal, _, _ = args
    cross = len(tensors) > 9
    if cross:
        cu, bound = cu[0], max(bound)
    batch = cu.numel() - 1
    hq, hk = tensors[1].size(0) // d, tensors[2].size(0) // d
    seed = native_plan(d, hq=hq, hk=hk, causal=causal, batch=batch, bound=bound,
                       window=_window(args[-1].window_size, causal)[1])
    current = seed.forward
    if PLANS[panel].long_first:
        current = 19 if d == 64 else 18
    elif PLANS[panel].rows == 64:
        current = 8

    # Match the actual raster and stats-loader fallback in launch(). A
    # partial sample can still use the same plan after changing offsets.
    full = not cross and tensors[0].size(0) == batch * bound and bound % 128 == 0
    if current in (20, 21) and batch % 4:
        current -= 2
    b = seed.backward
    if b == 40 and not full:
        b = 29
    if b == 33 and not full:
        b = 32
    if b == 30 and full:
        b = 9
    fwd = tuple(dict.fromkeys(i for i in forward if i != current))
    bwd = tuple(dict.fromkeys(i for i in backward if i != b))
    ids = []
    for f, g in zip_longest(fwd, bwd):
        if g:
            ids.append(base + CORE_STRIDE * BACKWARD_STRIDE * g)
        if f:
            ids.append(base + CORE_STRIDE * f)
    return tuple(ids)


def _compose(trials, base):
    """A pair of small isolated gains can clear the complete-sublayer gate."""
    best = {}
    for index, rows in trials.items():
        times = [
            sum(row["weight"] * row["timing"]["median_us"][arm] for row in rows)
            for arm in "AB"
        ]
        if times[1] <= 0 or times[1] >= times[0]:
            continue
        if any(min(row["timing"]["block_speedups"]) < 0.99 for row in rows):
            continue
        axis = (index // CORE_STRIDE) >= BACKWARD_STRIDE
        best[axis] = max(best.get(axis, (1.0, 0)), (times[0] / times[1], index))
    if len(best) == 2:
        return best[False][1] + best[True][1] - base
    return None


def measure(args, mask, examples, choices, policy, opening):
    """Share a single trial limit and deadline with panel and QKV selection."""
    started = time.monotonic()
    projected = args[-1].projection_precision == "mxfp8"
    # Small custom limits retain the existing panel-only or QKV search.
    if policy.max_trials < (6 if projected else 4) or not any(
        _core_axes(args, mask, p)[0] for p in choices
    ):
        return opening(policy)
    first = policy.max_trials - policy.max_trials // 3
    # Five slots are needed to screen a QKV coordinate and retest it.
    first = max(5, first) if projected else min(first, len(choices))
    if first == 1:
        base, results, metadata = 0, {}, {}
    else:
        base, results, *info = opening(replace(policy, max_trials=first))
        metadata = info[0] if info else {}
    remaining = policy.max_trials - first
    candidates = _proposals(args, mask, base)
    if not candidates or time.monotonic() - started >= policy.max_seconds:
        return base, results, metadata
    workspace = attention_plans.TrialWorkspace()

    rows = {}

    def evaluate(ids):
        # Finish all packs for a challenger before spending time compiling
        # the next. Single-pack trials share one baseline capture.
        groups = ((i,) for i in ids) if len(examples) > 1 else (ids,)
        for group in groups:
            left = policy.max_seconds - (time.monotonic() - started)
            if left <= 0:
                break
            _, measured = attention_plans.measure(
                examples,
                (base, *group),
                replace(policy, max_seconds=left),
                baseline=base,
                workspace=workspace,
            )
            rows.update(measured)

    # Keep the last slot for a measured composition or one more independent
    # coordinate. A repeated anchor does not consume a new candidate slot.
    count = min(len(candidates), remaining - int(remaining >= 4 and any(mask)))
    evaluate(candidates[:count])
    if count < remaining:
        extra = _compose(rows, base)
        if extra is None and count < len(candidates):
            extra = candidates[count]
        if extra is not None:
            evaluate((extra,))
    winner = attention_plans.best_plan(rows, policy.finalist_margin, base)
    from .._mxfp8_cute import BWD, COMPILERS, FWD

    for index, reports in rows.items():
        bwd, fwd = divmod(index // CORE_STRIDE, BACKWARD_STRIDE)
        # Zero fields inherit the selected panel, including shape-specific
        # dispatch. Persist only the measurements' explicit overrides.
        reports[0]["core_overrides"] = {
            axis: {**spec._asdict(), "options": COMPILERS[spec.compiler].options()}
            for axis, spec in (("forward", FWD[fwd]), ("backward", BWD[bwd]))
            if spec is not None
        }
    results.update(rows)
    metadata.update(
        core_base=base, core_choices=len(candidates), core_trials=list(rows)
    )
    return winner, results, metadata
