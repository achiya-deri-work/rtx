"""Noise-resistant proposal ordering for hierarchical search."""

import random


def parents(successes):
    """Keep journal order inside 1.5% bands anchored at each remaining minimum."""
    rows = sorted(
        (
            (row.score, i, row)
            for i, row in enumerate(successes)
            if row.outcome.timing_eligible
        )
    )
    result = []
    start = 0
    while start < len(rows):
        cutoff = rows[start][0] * 1.015
        end = start + 1
        while end < len(rows) and rows[end][0] <= cutoff:
            end += 1
        result.extend(row for _, _, row in sorted(rows[start:end], key=lambda t: t[1]))
        start = end
    return result


def proposal_rng(seed, name, state):
    # The persisted call ordinal includes rejected and empty proposals. A retry
    # in one arm cannot advance the random stream used by another arm.
    return random.Random(f"rtx-hierarchy-v2:{seed}:{name}:{state.proposal_calls}")


def challengers(scores, incumbent):
    """Keep the raw fastest and one early competitive reference, with a hard cap of two."""
    ranked = sorted((ms, cid) for cid, ms in scores.items() if cid != incumbent)
    if len(ranked) <= 2:
        return [cid for _, cid in ranked]
    fastest, first = ranked[0]
    second = next(
        (
            cid
            for cid, ms in scores.items()
            if cid not in (first, incumbent) and ms <= fastest * 1.015
        ),
        ranked[1][1],
    )
    return [first, second]


def early_reference(context):
    """Only saved MXFP8 MLPs have qualified early paired controls."""
    return (
        context.family == "mxfp8_recompute_mlp"
        and context.workload.get("backward_state") == "mxfp8"
    )
