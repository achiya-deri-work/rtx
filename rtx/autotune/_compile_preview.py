"""Predict CPU export demand without making any search decisions."""

from dataclasses import replace
import random

from .core import SearchHistory


def previews(tuner, history, statistics, rng, proposal, index, limit):
    """Forecast the next arm, then plausible alternatives from the same RNG.

    Assume the current candidate leaves the incumbent unchanged. Never create
    observations, update the bandit, or call external/model-fitting strategies.
    """
    from .bandit import AdaptiveBanditScheduler, UCB1Scheduler
    from .effort import ProgressiveBanditScheduler
    from .interactions import GroupedMutationSearch
    from .moe import MoEFamilySearch, PreparedComponentSearch
    from .sampling import StructuralSearch
    from .strategies import CoordinateLocalSearch, RandomSearch

    if type(tuner.scheduler) not in (ProgressiveBanditScheduler, AdaptiveBanditScheduler, UCB1Scheduler):
        return
    adapter = tuner.adapter
    cid = adapter.config_id(proposal.config)
    shadow = SearchHistory(list(history.observations), history.active_context_id,
                           history.excluded_config_ids | {cid}, history.retryable_config_ids - {cid})
    arms = {name: replace(state) for name, state in statistics.items()}
    if proposal.strategy in arms:
        current = arms[proposal.strategy]
        current.pulls += 1
        current.effective_pulls += 1
    names = tuple(arms)
    for rank in range(min(len(names), limit)):
        name = tuner.scheduler.select(names, arms, index + 1)
        if name not in names:
            break
        names = tuple(n for n in names if n != name)
        arms[name].unavailable_until = index + 2
        strategy = tuner.strategies[name]
        inner = strategy.inner if type(strategy) is MoEFamilySearch else strategy
        if type(inner) not in (PreparedComponentSearch, StructuralSearch, RandomSearch,
                               GroupedMutationSearch, CoordinateLocalSearch):
            continue
        if getattr(tuner, "backend_search", False):
            from ._stable import proposal_rng
            fork = proposal_rng(tuner.seed, name, arms[name])
        else:
            fork = random.Random(0)
            fork.setstate(rng.getstate())
        for candidate in strategy.propose(adapter, shadow, fork, 1):
            c = candidate.config
            if adapter.config_id(c) not in shadow.seen_ids and adapter.rejection(c) is None:
                yield rank, name, c
                break
