"""Bounded exploration and local schedule bundles for K512 forward only."""

from dataclasses import asdict, replace
from itertools import islice, takewhile

from ..configs.projection_pipeline import PREFIX, Pipeline, portfolio
from .core import Proposal, TuningBudget, flatten_features
from .first_hit import cached_first_hit, retrieve_candidates
from .orchestrator import AutotuneOrchestrator, ConfirmationPolicy, SequentialScheduler


def expand(axes, plans, rows, width, sms, limit):
    # Freeze both adjoints and include the previous complete controls. Never
    # expand the Cartesian product of forward schedules and gradient plans.
    extra = tuple(
        replace(plans[0], prepack=False, fwd=p.key)
        for p in islice(portfolio(rows, width, sms), max(16, limit))
    )
    opening = sorted(
        plans, key=lambda plan: plan.fwd not in ("handoff_4", "k256_full_n")
    )
    choices = (
        *opening[:1],
        *extra[:4],
        *opening[1:2],
        *extra[4:16],
        *opening[2:],
        *extra[16:],
    )
    return {**axes, "fwd": tuple(dict.fromkeys(p.fwd for p in choices))}, choices


def eligible(plan, plans, rows, width, sms):
    if not isinstance(plan.fwd, str) or not plan.fwd.startswith(PREFIX):
        return plan in plans
    if plan != replace(plans[0], prepack=False, fwd=plan.fwd):
        return False
    try:
        return Pipeline.parse(plan.fwd).legal(rows, width, sms)
    except ValueError:
        return False


def features(plan):
    if not plan.fwd.startswith(PREFIX):
        return {}
    p = Pipeline.parse(plan.fwd)
    return flatten_features(
        {**asdict(p), "smem": p.smem, "overlay": p.overlay}, "pipeline"
    )


def mutations(p):
    # Keep compiled GEMMs hot while exploring cheap producer changes.
    if p.engine in ("coop", "vector"):
        for vec in (4, 8, 16, 2):
            yield replace(p, engine="vector", store_m=64, store_n=vec, slots=0)
        yield replace(p, engine="coop", store_m=64, store_n=64, slots=2)
    for warps in (8, 4, 16, 2):
        yield replace(p, warps=warps)
    yield replace(p, pdl=1 - p.pdl)
    yield replace(p, pack="split" if p.pack == "joint" else "joint")
    for stages in (4, 3, 2):
        for early in (1, 0):
            yield replace(p, stages=stages, prefetch=early)
    for m, n, slots in (
        (64, 64, 2),
        (64, 32, 4),
        (128, 64, 1),
        (64, 128, 1),
        (128, 128, 1),
        (64, 64, 4),
    ):
        yield replace(p, store_m=m, store_n=n, slots=slots)
    for u in (1, 3, 0, 2):
        yield replace(p, unroll=u)
    yield replace(p, stripe=3 - p.stripe)
    for engine in ("coop", "ping", "async", "parallel"):
        yield replace(p, engine=engine, stages=4, k=128, prefetch=1, unroll=0)


class PipelineSearch:
    """Keep the fixed portfolio available throughout the search."""

    name = "projection_pipeline"

    def __init__(self, candidates, near):
        self.near = tuple(near)
        self.opening = tuple(dict.fromkeys((*self.near, *candidates)))

    def propose(self, adapter, history, rng, limit):
        if limit < 1:
            return []
        seen = history.seen_ids

        def available(c):
            return adapter.config_id(c) not in seen and adapter.rejection(c) is None

        # After the opening, always reserve every third slot for the
        # portfolio. Allow mutations to cross engine and packing boundaries.
        if len(seen) >= 8 and len(seen) % 3:
            ranked = sorted(
                (
                    o
                    for o in history.current
                    if o.outcome.timing_eligible and o.config.fwd.startswith(PREFIX)
                ),
                key=lambda o: o.score,
            )
            for parent in ranked[:3]:
                for p in mutations(Pipeline.parse(parent.config.fwd)):
                    c = replace(parent.config, fwd=p.key)
                    if available(c):
                        return [
                            Proposal(
                                c,
                                self.name,
                                parent_config_id=parent.config_id,
                                metadata={"reason": "mutation"},
                            )
                        ]
        for c in self.opening:
            if available(c):
                reason = "transfer" if c in self.near else "portfolio"
                return [Proposal(c, self.name, metadata={"reason": reason})]
        return []

    def observe(self, observation):
        pass


def transferred(adapter, store):
    # JsonlTuningStore is append-only. Freeze the donor prefix at the
    # first local observation. A resumed control cannot crowd out donor #2,
    # and later unrelated searches cannot silently change the opening.
    target = adapter.context.identifier
    before = takewhile(lambda r: r.get("context_id") != target, store.records(None))
    return retrieve_candidates(adapter, before, limit=2, per_context=2)


def tune_pipeline(adapter, store, candidates, *, policy, progress, refine):
    if not refine:
        cached = cached_first_hit(adapter, store, progress=progress)
        if cached is not None:
            return cached
    near = transferred(adapter, store)
    search = PipelineSearch(candidates, near)
    return AutotuneOrchestrator(
        adapter,
        store,
        [search],
        SequentialScheduler(((search.name, None),)),
        TuningBudget(policy.max_trials, policy.seconds),
        transfer_history=False,
        max_trials_includes_resumed=refine,
        confirmation=ConfirmationPolicy(policy.confirmation_repeats, 0.02, True),
        progress=progress,
    ).tune()
