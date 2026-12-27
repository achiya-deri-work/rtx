"""Budgeted orchestration for interchangeable autotuning strategies."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import statistics as python_statistics
import time
from typing import Callable, Generic, Mapping, Protocol, Sequence
from .._managed import tuning_resources

from .bandit import (
    AdaptiveBanditScheduler,
    ArmStatistics,
    UCB1Scheduler,
    observation_strategy_cost_s,
)
from .core import (
    ComposableTuningResult,
    ConfigT,
    KernelAdapter,
    Observation,
    Proposal,
    SearchHistory,
    TuningBudget,
    evaluate_proposal,
    observation_from_dict,
    stable_id,
    utc_now,
)
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .store import TuningStore
from .strategies import SearchStrategy


def _admission_stop(trials, remaining, rounds, margin, reserve, *, adaptive,
                    expert_portfolio=False, mlp=False, saved_mxfp8=False):
    """Estimate one more cold evaluation and a complete warm finalist comparison."""
    eligible = [o for o in trials if o.outcome.timing_eligible]
    if len(eligible) < 2:
        return None
    recent = trials[-5:]
    cost = python_statistics.median(o.elapsed_s for o in recent)
    if expert_portfolio:
        # Whole expert plans can change both forward and backward binaries.
        # After two eligible controls, budget for two cold builds before
        # risking the paired comparison. A cheap reused leg is a poor proxy
        # for switching families. This remains a soft admission estimate.
        cost = sum(sorted((o.elapsed_s for o in recent), reverse=True)[:2])
    elif (mlp and not (saved_mxfp8 and len(trials) < 4)
          and min(o.score for o in eligible) < eligible[0].score * (1 - margin)):
        # Saved MXFP8 starts with four structural probes. Let the median
        # estimate admit that opening while still reserving paired trials.
        # A warm structural neighbor can share most binaries with the last
        # candidate. Budget the next switch using cold observations too.
        cost = sum(sorted((o.elapsed_s for o in recent), reverse=True)[:2])
    repeats = [o.metadata.get("confirmation", {}) for o in eligible]
    warm = [c["elapsed_s"] / c["repeats"] for c in repeats
            if c.get("repeats") and c.get("elapsed_s", 0) > 0]
    # A cold compile belongs to the next proposal only. Paired evaluations
    # revisit up to three already compiled finalists.
    paired = 3 * rounds * python_statistics.median(warm) if warm else 0.
    if cost + max(reserve, paired) > remaining:
        return "predicted_confirmation_cost"
    # Allow the whole structural prefix and several adaptive moves. Only
    # truncate a plateau when the remaining budget buys few more probes.
    if adaptive and len(eligible) >= 8 and remaining <= reserve + 4 * cost:
        old = min(o.score for o in eligible[:-5])
        if min(o.score for o in eligible[-5:]) >= old * (1 - margin):
            return "diminishing_returns"
    return None


def _confirmation_deadline(started, seconds, elapsed, reserve, *, family, progressive, eligible):
    """Restore a bounded paired reserve consumed by a cold evaluation."""
    deadline = started + seconds
    if (progressive and eligible >= 2 and reserve > 0
            and family in ("mxfp8_recompute_mlp", "balanced_routing")):
        # A single cold trial cannot be preempted. Give an admitted pair its
        # reserved window, without allowing another search trial or retry.
        grace = min(reserve, .2 * seconds)
        deadline = max(deadline, min(started + elapsed + grace, deadline + grace))
    return deadline


class NoEligibleTimingError(RuntimeError):
    """No latency winner; optionally retain an independently checked seed.

    Offline tuning still fails. A runtime caller may execute the checked seed
    without promoting the unstable observations to a persistent winner.
    """

    def __init__(self, fallback_config=None, *, fallback_validation=None):
        super().__init__("autotuning produced no successful configurations with eligible timings")
        self.fallback_config = fallback_config
        self.fallback_validation = fallback_validation


@dataclass(frozen=True, slots=True)
class ConfirmationPolicy:
    """Repeat promising measurements before they can become incumbents."""

    repeats: int = 0
    contender_ratio: float = 0.0
    confirm_initial: bool = False

    def __post_init__(self) -> None:
        if self.repeats < 0:
            raise ValueError("confirmation repeats cannot be negative")
        if self.contender_ratio < 0:
            raise ValueError("confirmation contender ratio cannot be negative")


class StrategyScheduler(Protocol):
    name: str

    def select(
        self,
        names: Sequence[str],
        statistics: Mapping[str, ArmStatistics],
        trial_index: int,
    ) -> str | None: ...


@dataclass(slots=True)
class SequentialScheduler:
    """Deterministic strategy stages such as cost-model search then local search."""

    stages: Sequence[tuple[str, int | None]]
    name: str = "sequential"

    def select(
        self,
        names: Sequence[str],
        statistics: Mapping[str, ArmStatistics],
        trial_index: int,
    ) -> str | None:
        consumed = 0
        for name, budget in self.stages:
            if name not in names:
                raise ValueError(f"sequential scheduler references unknown strategy {name!r}")
            if budget is None or trial_index < consumed + budget:
                return (
                    name
                    if statistics[name].unavailable_until <= trial_index
                    else None
                )
            consumed += budget
        return self.stages[-1][0] if self.stages else None


class AutotuneOrchestrator(Generic[ConfigT]):
    """Evaluate, persist, and route budget among arbitrary search strategies."""

    def __init__(
        self,
        adapter: KernelAdapter[ConfigT],
        store: TuningStore[ConfigT],
        strategies: Sequence[SearchStrategy[ConfigT]],
        scheduler: StrategyScheduler,
        budget: TuningBudget = TuningBudget(),
        *,
        seed: int = 0,
        resume: bool = True,
        max_trials_includes_resumed: bool = False,
        transfer_history: bool = True,
        confirmation: ConfirmationPolicy = ConfirmationPolicy(),
        progress: Callable[[str], None] | None = None,
        coverage_proposals: Sequence[Proposal[ConfigT]] = (),
        started_at: float | None = None,
    ) -> None:
        if not strategies:
            raise ValueError("at least one search strategy is required")
        names = [strategy.name for strategy in strategies]
        if len(names) != len(set(names)):
            raise ValueError("strategy names must be unique")
        self.adapter = adapter
        self.store = store
        self.strategies = {strategy.name: strategy for strategy in strategies}
        self.scheduler = scheduler
        self.budget = budget
        self.seed = seed
        self.resume = resume
        self.max_trials_includes_resumed = max_trials_includes_resumed
        self.transfer_history = transfer_history
        self.confirmation = confirmation
        self.progress = progress
        self.coverage_proposals = tuple(coverage_proposals)
        self.started_at=started_at
        self.pool_audit = None
        self.initial_fallback = None
        self.opening_evidence = None
        self.backend_search = False
        self.checkpoint_key = None
        self.finalist_rounds = 0
        self.finalist_margin = 0.005
        self.finalist_reserve_s = 0.
        self.adaptive_admission = False
        self.admission_reason: Callable[[], str | None] | None = None
        self.nearby_seed = None
        self.retain_block_candidates = False
        self.paired_proposal: Callable[[ConfigT], Proposal[ConfigT] | None] | None = None
        self.effort_contract = None
        self.final_proposal: Callable[[ConfigT], Proposal[ConfigT] | None] | None = None

    def _log(self, started: float, message: str) -> None:
        if self.progress is not None:
            self.progress(f"[{time.monotonic() - started:8.2f}s] {message}")

    @staticmethod
    def _reward(before: float, observation: Observation[ConfigT]) -> float:
        if not observation.outcome.timing_eligible:
            return -0.01
        if not math.isfinite(before):
            return 0.05
        improvement = max(0.0, math.log(before / observation.score))
        return 0.002 + improvement

    @tuning_resources
    def tune(self) -> ComposableTuningResult[ConfigT]:
        from .store import tuning_session_lock
        from .measurement import timing_session
        with tuning_session_lock(self.store, self.adapter.context), timing_session(self.adapter.context.family):
            return self._tune_locked()

    def _tune_locked(self) -> ComposableTuningResult[ConfigT]:
        started = time.monotonic() if self.started_at is None else self.started_at
        final_seconds = max(0., self.budget.time_budget_s - self.finalist_reserve_s)
        terminal = self.final_proposal is not None and self.budget.max_trials > 1
        search_limit = self.budget.max_trials - int(terminal)
        search_seconds = max(0., final_seconds - (min(.5, .1 * final_seconds) if terminal else 0.))
        rng = random.Random(self.seed)
        restored: list[Observation[ConfigT]] = []
        if self.resume:
            source_context = None if self.transfer_history else self.adapter.context
            for record in self.store.records(source_context):
                if (
                    record.get("family") != self.adapter.context.family
                    or int(record.get("kernel_revision", -1))
                    != self.adapter.context.kernel_revision
                ):
                    continue
                try:
                    observation=observation_from_dict(self.adapter, record)
                    rejection=self.adapter.rejection(observation.config)
                    if rejection is not None:
                        # Current legality wins over a previously timed cache
                        # entry. Keep the historical trial count, but never
                        # restore its latency as an eligible winner.
                        observation.outcome=TrialOutcome(rejection[0],error=rejection[1])
                    restored.append(observation)
                except (KeyError, TypeError, ValueError):
                    continue
        final_records = [o for o in restored if o.strategy == "final_challenger"]
        history = SearchHistory([o for o in restored if o.strategy != "final_challenger"],
                                self.adapter.context.identifier)
        # A terminal comparison belongs to the exact challenger geometry.
        # Keep it out of native rankings, but reuse it on budget refinement.
        terminal_by_id = {
            o.config_id: o for o in final_records
            if o.context_id == self.adapter.context.identifier
            and (o.outcome.timing_eligible or o.outcome.metadata.get("screen_only") or not o.successful)
        }
        by_config = {}
        for item in history.current:
            by_config.setdefault(item.config_id, []).append(item)
        # A stable screen is exhausted relative to its incumbent. Re-establish
        # an anchor if no eligible timing survived reload or legality checks.
        need_anchor = history.best is None
        history.retryable_config_ids.update(cid for cid,items in by_config.items()
            if all(item.successful and not item.outcome.timing_eligible
                   and (need_anchor or not item.outcome.metadata.get("screen_only")) for item in items))
        incomplete = getattr(self.store, "incomplete_candidates", None)
        abandoned = (
            []
            if incomplete is None
            else list(incomplete(self.adapter.context.identifier))
        )
        abandoned_ids = {
            str(item.get("config_id", "")) for item in abandoned
        } - {""}
        abandoned_ids -= {o.config_id for o in restored if o.context_id == self.adapter.context.identifier}
        history.excluded_config_ids.update(abandoned_ids)
        resumed_native = len(history.current) + len(abandoned_ids) if self.max_trials_includes_resumed else 0
        resumed_final = (sum(o.context_id == self.adapter.context.identifier for o in final_records)
                         if self.max_trials_includes_resumed else 0)
        resumed_active = resumed_native + resumed_final
        session_id = self.store.start_session(
            self.adapter.context,
            {
                "scheduler": self.scheduler.name,
                "strategies": list(self.strategies),
                "budget": {
                    "max_trials": self.budget.max_trials,
                    "time_budget_s": self.budget.time_budget_s,
                },
                "seed": self.seed,
                "resumed_observations": len(restored),
                "resumed_active_budget": resumed_active,
                "max_trials_includes_resumed": self.max_trials_includes_resumed,
                "candidate_pool": self.pool_audit,
            },
        )
        statistics = {name: ArmStatistics() for name in self.strategies}
        initialize = getattr(self.scheduler, "initialize", None)
        if initialize is not None:
            initialize(
                statistics,
                history,
                self.adapter.context.features(),
            )
        if self.checkpoint_key and history.current:
            checkpoint = history.current[-1].metadata.get('search_checkpoint')
            if checkpoint is not None:
                if (checkpoint.get('key') != self.checkpoint_key or
                        checkpoint.get('count') != len(history.current) or
                        checkpoint.get('history_digest') != stable_id([
                            (o.config_id, o.outcome.status) for o in history.current]) or
                        set(checkpoint.get('statistics', {})) != set(statistics)):
                    raise ValueError('progressive search checkpoint is incompatible with this policy/history')
                def tuples(value):
                    return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
                rng.setstate(tuples(checkpoint['rng']))
                history.excluded_config_ids.update(checkpoint.get('excluded_ids', []))
                statistics = {name: ArmStatistics(**value)
                              for name, value in checkpoint['statistics'].items()}
        evaluated = 0
        if abandoned:
            self.store.record_event(
                session_id,
                "abandoned_candidates_recovered",
                {
                    "context_id": self.adapter.context.identifier,
                    "count": len(abandoned),
                    "config_ids": sorted(abandoned_ids),
                    "attempt_ids": sorted(
                        str(item.get("attempt_id", "")) for item in abandoned
                    ),
                },
            )
            self._log(
                started,
                f"RECOVER excluded {len(abandoned_ids)} incomplete candidate(s)",
            )

        def confirm(
            observation: Observation[ConfigT],
            proposal: Proposal[ConfigT],
            incumbent_score: float,
            captures,
        ) -> None:
            policy = self.confirmation
            if policy.repeats == 0 or not observation.successful or observation.outcome.metadata.get("screen_only"):
                return
            is_initial = proposal.strategy == "initial"
            contender = math.isfinite(incumbent_score) and (
                observation.score
                <= incumbent_score * (1.0 + policy.contender_ratio)
            )
            if not ((is_initial and policy.confirm_initial) or contender):
                return
            screen = observation.outcome
            outcomes = [screen]
            confirmation_started = time.monotonic()
            for _ in range(policy.repeats):
                try:
                    if captures and len(captures) == 1 and screen.timing_eligible:
                        from .interleaved import repeat_measurement
                        outcome = repeat_measurement(captures[0], screen)
                    else:
                        outcome = self.adapter.evaluate(proposal.config)
                except Exception as exc:
                    outcome = TrialOutcome(
                        "runtime_error",
                        error=f"{type(exc).__name__}: {exc}"[:4000],
                    )
                outcomes.append(outcome)
                # One failed repeat invalidates the candidate. In particular,
                # do not launch again after a sticky device fault. Persist the
                # failed outcome below before run() propagates the fatal error.
                if not outcome.successful:
                    break
            successful = [item for item in outcomes if item.successful]
            timings = [
                timing
                for item in successful
                for timing in item.timings_ms
            ]
            if timings:
                median_ms = float(python_statistics.median(timings))
            elif successful:
                median_ms = float(
                    python_statistics.median(
                        float(item.median_ms) for item in successful
                    )
                )
            else:
                median_ms = None
            failed = next((item for item in outcomes if not item.successful), None)
            if failed is not None:
                observation.outcome = failed
            elif median_ms is not None:
                compile_values = [
                    float(item.compile_ms)
                    for item in successful
                    if item.compile_ms is not None
                ]
                error_values = [
                    float(item.max_abs_error)
                    for item in successful
                    if item.max_abs_error is not None
                ]
                observation.outcome = TrialOutcome(
                    "ok",
                    median_ms=median_ms,
                    timings_ms=timings,
                    compile_ms=(
                        None if not compile_values else sum(compile_values)
                    ),
                    max_abs_error=(
                        None if not error_values else max(error_values)
                    ),
                    metadata=dict(screen.metadata),
                )
                if any("sampling" in item.metadata for item in outcomes):
                    from .measurement import runtime_timing_metadata
                    quality = runtime_timing_metadata(timings)
                    if any(not item.timing_eligible for item in outcomes):
                        quality["sampling"]["collection"]["stationary"] = False
                    observation.outcome.metadata.update(quality)
            confirmation_elapsed = time.monotonic() - confirmation_started
            observation.elapsed_s += confirmation_elapsed
            observation.finished_at = utc_now()
            observation.metadata["confirmation"] = {
                "repeats": policy.repeats,
                "screen_outcome": screen.as_dict(),
                "outcomes": [item.as_dict() for item in outcomes[1:]],
                "successful_runs": len(successful),
                "elapsed_s": confirmation_elapsed,
            }

        from .compile_ahead import _active
        compiler = _active.get()
        if self.adapter.context.family not in (
            "balanced_routing", "mxfp8_balanced_experts", "mxfp8_recompute_mlp"
        ):
            compiler = None

        from .interleaved import collect_capture, remember_candidate
        from .measurement import _session, screen_against
        graph_cache = {}
        retain_early = False
        if self.backend_search:
            from ._stable import early_reference
            retain_early = early_reference(self.adapter.context)
        keep_graphs = bool(self.finalist_rounds and _session.get() is not None)
        capture_trial = keep_graphs or bool(self.confirmation.repeats and _session.get() is not None)

        def within_budget(config):
            if not self.backend_search or self.adapter.context.family != "mxfp8_recompute_mlp":
                return True
            from ._hierarchy import affordable
            return affordable(config, self.budget.time_budget_s, history, self.adapter.context.workload)

        def run(proposal: Proposal[ConfigT], following=()) -> Observation[ConfigT]:
            nonlocal evaluated
            before = math.inf if history.best is None else history.best.score
            config_id = self.adapter.config_id(proposal.config)
            attempt_id = stable_id(
                {
                    "session_id": session_id,
                    "sequence": evaluated,
                    "context_id": self.adapter.context.identifier,
                    "config_id": config_id,
                },
                32,
            )
            self.store.record_event(
                session_id,
                "candidate_started",
                {
                    "attempt_id": attempt_id,
                    "sequence": evaluated,
                    "context_id": self.adapter.context.identifier,
                    "family": self.adapter.context.family,
                    "kernel_revision": self.adapter.context.kernel_revision,
                    "config_id": config_id,
                    "config": dict(self.adapter.serialize(proposal.config)),
                    "features": dict(self.adapter.features(proposal.config)),
                    "strategy": proposal.strategy,
                    "parent_config_id": proposal.parent_config_id,
                    "coordinate": proposal.coordinate,
                    "coordinate_value": proposal.coordinate_value,
                    "metadata": dict(proposal.metadata),
                },
            )
            self._log(started, f"TRY  {proposal.strategy} {config_id}")
            wait = 0.0
            if compiler is not None and self.adapter.rejection(proposal.config) is None:
                begin = time.monotonic()
                upcoming = []
                limit = min(compiler.depth, search_limit - resumed_active - evaluated)
                seen = history.seen_ids | {config_id}
                for other in following:
                    if not within_budget(other.config):
                        continue
                    if 1 + len(upcoming) >= limit:
                        break
                    cid = self.adapter.config_id(other.config)
                    if cid not in seen and self.adapter.rejection(other.config) is None:
                        seen.add(cid)
                        upcoming.append(other.config)
                if not upcoming and limit > 1 and getattr(compiler, "speculate", False):
                    from ._compile_preview import previews
                    forecast = previews(self, history, statistics, rng, proposal,
                                        resumed_native + evaluated, min(limit - 1, 3))
                    if self.backend_search:
                        forecast = (item for item in forecast if within_budget(item[2]))
                    compiler.prepare(self.adapter.context, proposal.config,
                                     forecast=forecast, deadline=started + search_seconds)
                elif getattr(compiler, "auto", False):
                    compiler.prepare(self.adapter.context, proposal.config, upcoming,
                                     deadline=started + search_seconds)
                else:
                    compiler.prepare(self.adapter.context, proposal.config, upcoming)
                wait = time.monotonic() - begin
            with screen_against(before), collect_capture(capture_trial) as captures:
                observation = evaluate_proposal(
                    self.adapter, proposal, session_id=session_id, sequence=evaluated,
                )
            if wait:
                observation.elapsed_s += wait
                observation.metadata["compile_ahead_wait_s"] = wait
            observation.metadata = {
                **observation.metadata,
                "attempt_id": attempt_id,
            }
            reference = observation.outcome
            confirm(observation, proposal, before, captures)
            if keep_graphs and captures:
                remember_candidate(graph_cache, observation, captures, reference,
                                   self.adapter.config_id(self.adapter.initial_config), stable=retain_early)
            evaluated += 1
            history.observations.append(observation)
            history.retryable_config_ids.discard(observation.config_id)
            arm = statistics.get(proposal.strategy)
            try:
                if arm is not None:
                    reward_fn = getattr(self.scheduler, "reward", self._reward)
                    reward = float(reward_fn(before, observation))
                    update = getattr(self.scheduler, "update", None)
                    if update is not None:
                        update(statistics, proposal.strategy, reward, observation)
                    else:
                        arm.pulls += 1
                        arm.successes += int(observation.successful)
                        arm.elapsed_s += observation_strategy_cost_s(observation)
                        arm.reward_sum += reward
            except Exception:
                # A strategy/scheduler bug must not erase a completed GPU
                # measurement. Recovery can rebuild state from this evidence.
                self.store.record_observation(observation)
                raise
            if self.checkpoint_key and proposal.strategy != "final_challenger":
                observation.metadata['search_checkpoint'] = dict(
                    key=self.checkpoint_key, count=len(history.current), rng=rng.getstate(),
                    history_digest=stable_id([(o.config_id, o.outcome.status) for o in history.current]),
                    excluded_ids=sorted(history.excluded_config_ids),
                    statistics={name: arm.as_dict() for name, arm in statistics.items()})
            self.store.record_observation(observation)
            self.store.record_event(session_id, 'candidate_completed', dict(
                attempt_id=attempt_id, sequence=observation.sequence,
                context_id=observation.context_id, config_id=observation.config_id,
                observation_id=observation.observation_id, status=observation.outcome.status))
            self._log(
                started,
                f"SAVE {proposal.strategy} {observation.config_id} "
                f"{observation.outcome.status}"
                + ("" if observation.outcome.median_ms is None else f" {observation.score * 1000:.3f}us")
                + (" timing_ineligible" if observation.outcome.successful and not observation.outcome.timing_eligible else "")
                + (
                    ""
                    if observation.outcome.error is None
                    else " "
                    + " ".join(observation.outcome.error.splitlines())[:240]
                ),
            )
            # Sticky CUDA launch faults poison all subsequent work in this
            # process. The observation is already durable; abort now so a
            # supervisor can resume past it in a fresh device context.
            if observation.outcome.error is not None:
                raise_if_fatal_device_context_error(observation.outcome.error)
            return observation

        initial_id = self.adapter.config_id(self.adapter.initial_config)
        if (
            initial_id not in history.seen_ids | abandoned_ids
            and resumed_active + evaluated < search_limit
            and time.monotonic()-started<search_seconds
        ):
            initial = run(Proposal(self.adapter.initial_config, "initial"), self.coverage_proposals)
            # An accelerated opening may replace the usual seed. Its failure
            # consumes a trial, then the original legal seed can restore coverage.
            if (not initial.successful and self.initial_fallback is not None
                    and resumed_active + evaluated < search_limit
                    and time.monotonic() - started < search_seconds
                    and self.adapter.config_id(self.initial_fallback) not in history.seen_ids | abandoned_ids
                    and self.adapter.rejection(self.initial_fallback) is None):
                initial = run(Proposal(self.initial_fallback, "initial"), self.coverage_proposals)
            if not initial.successful:
                self.store.finish_session(
                    session_id,
                    {"status": "failed", "reason": "initial configuration failed"},
                )
                raise RuntimeError(
                    f"initial configuration failed: {initial.outcome.status}: {initial.outcome.error}"
                )

        # Deterministic, resumable structural coverage precedes exploitation.
        # These trials share the ordinary budget, journal, correctness gates,
        # confirmations and history; they are not unrecorded pilot timings.
        admission_stop = None

        def stop_search(*, adaptive=False):
            nonlocal admission_stop
            elapsed = time.monotonic() - started
            if admission_stop or elapsed >= search_seconds:
                return True
            if adaptive and self.backend_search:
                from ._hierarchy import plateau
                if plateau(history.current, self.adapter.context.workload):
                    admission_stop = "backend_plateau"
                    return True
            if adaptive and self.admission_reason is not None:
                admission_stop = self.admission_reason()
                return admission_stop is not None
            if self.adaptive_admission and self.finalist_rounds and self.finalist_reserve_s:
                admission_stop = _admission_stop(
                    [o for o in history.current if o.session_id == session_id],
                    search_seconds + self.finalist_reserve_s - elapsed,
                    self.finalist_rounds, self.finalist_margin, self.finalist_reserve_s,
                    adaptive=adaptive,
                    mlp=self.adapter.context.family == "mxfp8_recompute_mlp",
                    saved_mxfp8=self.adapter.context.workload.get("backward_state") == "mxfp8",
                    expert_portfolio=(
                        self.adapter.context.family == "mxfp8_balanced_experts"
                        and (self.pool_audit or {}).get("generation_skipped") == "explicit_pool_full"
                    ))
            return admission_stop is not None

        coverage_evaluated = 0
        opening = list(self.coverage_proposals)
        # Mutable local winners are hints only on a fresh search. They never
        # change the progressive checkpoint key or contribute their old score.
        if self.nearby_seed is not None and not resumed_active:
            seed = self.nearby_seed()
            if seed is not None and self.adapter.rejection(seed) is None:
                cid = self.adapter.config_id(seed)
                if cid not in history.seen_ids and all(
                        self.adapter.config_id(p.config) != cid for p in opening[:2]):
                    opening.insert(1, Proposal(seed, "nearby_shape"))
        while opening:
            if self.backend_search:
                from ._hierarchy import reorder
                # Coverage shares the old ten-slot allocation. Count only
                # recorded opening trials when resuming a partial sweep.
                if sum("backend_role" in o.metadata for o in history.current) >= 10:
                    break
                opening = reorder(self.adapter.context.family, opening, history)
                if len(history.current) < 8 and opening[0].metadata.get("backend_role") == "deferred":
                    break
            proposal = opening.pop(0)
            if not within_budget(proposal.config):
                continue
            if resumed_active + evaluated >= search_limit or stop_search():
                break
            if self.adapter.config_id(proposal.config) in history.seen_ids:
                continue
            if self.adapter.rejection(proposal.config) is not None:
                history.excluded_config_ids.add(self.adapter.config_id(proposal.config))
                continue
            run(proposal, opening if compiler else ())
            coverage_evaluated += 1

        names = tuple(self.strategies)
        empty_attempts = 0
        while resumed_active + evaluated < self.budget.max_trials:
            if resumed_active + evaluated >= search_limit:
                # The reserved slot is available for native exploration only
                # when the current native winner already has a final comparison.
                best_native = history.best
                if not terminal_by_id or best_native is None or not terminal:
                    break
                challenger = self.final_proposal(best_native.config)
                if challenger is None or self.adapter.config_id(challenger.config) not in terminal_by_id:
                    break
            if stop_search(adaptive=True):
                break
            trial_index = resumed_native + evaluated
            # An optional whole-component mutation of the measured winner.
            # Charge it to the native budget, keeping the terminal slot intact.
            if self.paired_proposal is not None and trial_index % 8 == 6 and history.best is not None:
                paired = self.paired_proposal(history.best.config)
                if (paired is not None
                        and self.adapter.config_id(paired.config) not in history.seen_ids | abandoned_ids
                        and within_budget(paired.config) and self.adapter.rejection(paired.config) is None):
                    run(paired)
                    continue
            arm_name = self.scheduler.select(names, statistics, trial_index)
            if arm_name is None:
                break
            strategy = self.strategies[arm_name]
            snapshot = getattr(self.scheduler, "snapshot", None)
            self.store.record_event(
                session_id,
                "strategy_selected",
                {
                    "trial": trial_index,
                    "strategy": arm_name,
                    "statistics": {
                        name: arm.as_dict() for name, arm in statistics.items()
                    },
                    "scheduler_state": (
                        None
                        if snapshot is None
                        else snapshot(names, statistics, trial_index)
                    ),
                },
            )
            proposal_started = time.monotonic()
            try:
                stream = rng
                if self.backend_search:
                    from ._stable import proposal_rng
                    stream = proposal_rng(self.seed, arm_name, statistics[arm_name])
                proposals = strategy.propose(self.adapter, history, stream, 1)
                take_audit = getattr(strategy, 'take_audit', None)
                if take_audit is not None:
                    audit = take_audit()
                    if audit is not None:
                        self.store.record_event(session_id, 'strategy_candidate_ranking',
                                                {'strategy': arm_name, 'trial': trial_index, **audit})
            except Exception as exc:
                proposal_elapsed_s = time.monotonic() - proposal_started
                statistics[arm_name].proposal_calls += 1
                statistics[arm_name].proposal_elapsed_s += proposal_elapsed_s
                statistics[arm_name].proposal_errors += 1
                statistics[arm_name].unavailable_until = trial_index + len(names)
                self.store.record_event(
                    session_id,
                    "strategy_error",
                    {
                        "trial": trial_index,
                        "strategy": arm_name,
                        "proposal_elapsed_s": proposal_elapsed_s,
                        "error": f"{type(exc).__name__}: {exc}"[:4000],
                    },
                )
                empty_attempts += 1
                if empty_attempts >= len(names) * 2:
                    break
                continue
            proposal_elapsed_s = time.monotonic() - proposal_started
            statistics[arm_name].proposal_calls += 1
            statistics[arm_name].proposal_elapsed_s += proposal_elapsed_s
            proposals = [
                proposal
                for proposal in proposals
                if self.adapter.config_id(proposal.config)
                not in history.seen_ids | abandoned_ids
            ]
            legal=[]
            for proposal in proposals:
                if not within_budget(proposal.config):
                    continue
                rejection=self.adapter.rejection(proposal.config)
                if rejection is None:legal.append(proposal)
                else:
                    cid=self.adapter.config_id(proposal.config)
                    history.excluded_config_ids.add(cid)
                    self.store.record_event(session_id,'static_rejected',
                        {'config_id':cid,'reason':rejection[1],'strategy':arm_name})
            proposals=legal
            if not proposals:
                statistics[arm_name].proposal_empty += 1
                empty_attempts += 1
                statistics[arm_name].unavailable_until = trial_index + len(names)
                self.store.record_event(
                    session_id,
                    "strategy_empty",
                    {"trial": trial_index, "strategy": arm_name},
                )
                if empty_attempts >= len(names) * 2:
                    break
                continue
            empty_attempts = 0
            proposal = proposals[0]
            if stop_search(adaptive=True):
                break
            proposal.strategy = arm_name
            proposal.metadata = {
                **proposal.metadata,
                "proposal_elapsed_s": proposal_elapsed_s,
            }
            observation = run(proposal)
            strategy.observe(observation)

        best = history.best
        if best is None:
            self.store.finish_session(session_id, {"status": "failed", "reason": "no successful trials"})
            initial_id = self.adapter.config_id(self.adapter.initial_config)
            checked_seed = next((item for item in history.successful
                if item.config_id == initial_id and item.session_id == session_id
                and item.outcome.max_abs_error is not None
                and math.isfinite(item.outcome.max_abs_error)), None)
            raise NoEligibleTimingError(None if checked_seed is None else checked_seed.config)
        final_observation = None
        if terminal:
            proposal = self.final_proposal(best.config)
            if proposal is not None and self.adapter.rejection(proposal.config) is None:
                proposal.strategy = "final_challenger"
                proposal.parent_config_id = best.config_id
                cid = self.adapter.config_id(proposal.config)
                if cid != best.config_id:
                    final_observation = terminal_by_id.get(cid)
                    if final_observation is not None:
                        history.observations.append(final_observation)
                    elif (cid not in abandoned_ids and resumed_active + evaluated < self.budget.max_trials
                          and time.monotonic() - started < final_seconds):
                        final_observation = run(proposal)
                    if (final_observation is not None and final_observation.outcome.timing_eligible
                            and final_observation.score < best.score * (1 - self.finalist_margin)):
                        best = final_observation
        decision = None
        search_elapsed = time.monotonic() - started
        selected_score = best.score
        if self.finalist_rounds:
            from .paired_promotion import promote
            deadline = _confirmation_deadline(
                started, self.budget.time_budget_s, search_elapsed, self.finalist_reserve_s,
                family=self.adapter.context.family, progressive=self.adaptive_admission,
                eligible=sum(o.session_id == session_id and o.outcome.timing_eligible
                             for o in history.current))
            decision = promote(self.adapter, self.store, history, session_id,
                rounds=self.finalist_rounds, margin=self.finalist_margin,
                deadline=deadline, seed=self.seed, graph_cache=graph_cache, stable=self.backend_search)
            best = next(o for o in history.successful if o.config_id == decision['config_id'])
            selected_score = decision['median_ms']
        elapsed = time.monotonic() - started
        status = (
            "budget_exhausted"
            if resumed_active + evaluated >= self.budget.max_trials
            or search_elapsed >= search_seconds or admission_stop
            else "complete"
        )
        self.store.finish_session(
            session_id,
            {
                "status": status,
                "best_config_id": best.config_id,
                "best_median_ms": selected_score,
                "winner_decision": decision,
                "search_elapsed_s": search_elapsed,
                "finalist_evaluations": (0 if decision is None or decision.get('reused') or
                    decision.get('confirmation') is None else decision['confirmation']['evaluations']),
                "evaluated_trials": evaluated,
                "elapsed_s": elapsed,
                "resumed_trials": resumed_active,
                "final_challenger": None if final_observation is None else final_observation.config_id,
                "stop_reason": ('trial_budget' if resumed_active+evaluated>=self.budget.max_trials
                                else admission_stop if admission_stop
                                else 'confirmation_reserve' if search_elapsed>=search_seconds and self.finalist_reserve_s
                                else 'time_budget' if elapsed>=self.budget.time_budget_s else 'search_exhausted'),
                "confirmation_evaluations":sum(len(o.metadata.get('confirmation',{}).get('outcomes',[]))
                    for o in history.current if o.session_id==session_id),
                "proposal_elapsed_s":sum(a.proposal_elapsed_s for a in statistics.values()),
            },
        )
        structural_coverage=None
        if self.adapter.context.family=='mxfp8_bwd':
            from .._bwd_search import backward_coverage
            from ..kernels.mxfp8 import MXFP8Problem
            w=self.adapter.context.workload
            structural_coverage=backward_coverage(
                [o.config for o in history.current if o.outcome.timing_eligible],
                MXFP8Problem(w['m'],w['n'],w['k']))
        block_candidates = []
        if self.retain_block_candidates:
            # Only a block comparison may promote these. Keep the component
            # winner and its confirmation decision independent.
            confirmation = (decision or {}).get("confirmation") or {}
            excluded = set(confirmation.get("invalid", ())) | set(confirmation.get("timing_unreliable", ()))
            seen = set()
            for row in sorted(history.successful, key=lambda o: o.score):
                if (row.config_id in seen or row.config_id in excluded or not row.outcome.timing_eligible
                        or self.adapter.rejection(row.config) is not None):
                    continue
                seen.add(row.config_id)
                block_candidates.append(row.config.to_dict())
                if len(block_candidates) == 3:
                    break
        return ComposableTuningResult(
            config=best.config,
            median_ms=selected_score,
            session_id=session_id,
            context_id=self.adapter.context.identifier,
            evaluated_trials=evaluated,
            elapsed_s=elapsed,
            strategy_trials={**{name: arm.pulls for name, arm in statistics.items()},
                             **({"coverage": coverage_evaluated} if self.coverage_proposals else {}),
                             **({"final_challenger": int(final_observation.session_id == session_id)}
                                if final_observation is not None else {})},
            store_path=None if self.store.path is None else str(self.store.path),
            winner_decision=decision,
            tuning_evidence=(None if self.effort_contract is None else dict(
                schema=1, contract=self.effort_contract, attempted_trials=resumed_active+evaluated,
                admission_stop=admission_stop,
                **({"opening": self.opening_evidence} if self.opening_evidence else {}),
                **({"block_candidates": block_candidates} if block_candidates else {}),
                context_id=self.adapter.context.identifier, session_id=session_id,
                backward_coordinate_revision=self.adapter.context.tags.get('runtime_backward_coordinate_revision'),
                structural_coverage=structural_coverage,
                finalist_rounds=(len(decision['confirmation']['rounds']) if decision and
                    decision.get('confirmation') and decision['confirmation']['status']=='complete' else 0),
                finalist_margin=self.finalist_margin, winner_decision=decision,
                promotion_revision=decision.get('promotion_revision') if decision else None)),
        )


__all__ = [
    "AdaptiveBanditScheduler",
    "ArmStatistics",
    "AutotuneOrchestrator",
    "ConfirmationPolicy",
    "SequentialScheduler",
    "StrategyScheduler",
    "UCB1Scheduler",
]
