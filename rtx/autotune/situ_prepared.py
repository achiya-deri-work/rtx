"""Paired whole-update selection for optimizer-published H128 training graphs.

The caller owns disposable matched training states and verifies their equality
before returning any timings. A campaign is inseparable: all schedules must
have the same four groups. Do not reuse individual first-hit observations.
"""

import math
import time
from dataclasses import asdict, dataclass
from statistics import median

import torch

from .core import (
    ComposableTuningResult,
    DiscreteKernelAdapter,
    KernelContext,
    Proposal,
    evaluate_proposal,
    stable_id,
)
from .legacy import DeviceFingerprint
from .outcomes import TrialOutcome
from .store import JsonlTuningStore, tuning_session_lock


@dataclass(frozen=True)
class PreparedSchedule:
    publication: str
    backward: str


class PreparedCacheMiss(LookupError):
    """No complete paired measurement matches this training context."""


@dataclass(frozen=True)
class PreparedWorkload:
    tokens: int
    width: int
    experts: int
    optimizer: str
    depth: int
    hidden: int = 128
    top_k: int = 4

    def candidates(self):
        if self.hidden != 128 or self.top_k != 4:
            raise ValueError("Expected H128 top-four experts")
        if (
            (self.tokens, self.width, self.experts)
            == (
                32768,
                768,
                128,
            )
            and self.depth in (4, 8)
            and self.optimizer in ("muon", "adamw")
        ):
            return tuple(PreparedSchedule(p, "panel") for p in ("grouped", "per_bank"))
        if (
            (self.width, self.experts, self.depth) == (512, 32, 1)
            and self.tokens in (4096, 8192)
            and self.optimizer == "adamw"
        ):
            return tuple(
                PreparedSchedule(p, b)
                for b in ("restore", "direct_max", "gate")
                for p in ("per_bank", "grouped")
            )
        raise ValueError("No prepared training schedules for this workload")


def select(groups):
    """Require a repeatable improvement over the first (incumbent) plan."""
    scores = {}
    for plan, values in groups.items():
        if len(values) != 4 or any(
            len(g) != 4
            or not all(
                type(x) in (int, float) and math.isfinite(x) and x > 0 for x in g
            )
            for g in values
        ):
            raise ValueError(
                "Expected four groups of four positive complete update times"
            )
        scores[plan] = list(map(median, values))
    baseline = next(iter(scores))
    ratios = {
        p: [a / b for a, b in zip(scores[baseline], ms, strict=True)]
        for p, ms in scores.items()
    }
    winner = baseline
    for p, r in ratios.items():
        if sum(v > 1 for v in r) >= 3 and median(r) > max(
            1.002, median(ratios[winner])
        ):
            winner = p
    return winner, ratios


def _search(ctx, plans, store, measure):
    started = time.monotonic()

    def choice(batch):
        if set(batch) != set(plans):
            raise ValueError("Expected a complete set of matched schedules")
        return select({p: batch[p] for p in plans})

    def result(batch, session, n):
        winner, ratios = choice(batch)
        return ComposableTuningResult(
            winner,
            median(map(median, batch[winner])),
            session,
            ctx.identifier,
            n,
            time.monotonic() - started,
            {"paired": n},
            str(store.path),
            winner_decision={
                "ratios": {stable_id(asdict(k)): r for k, r in ratios.items()}
            },
        )

    with tuning_session_lock(store, ctx):
        sessions = {}
        for row in store.records(ctx):
            try:
                p = PreparedSchedule(**row["config"])
                outcome = row["outcome"]
                groups = outcome["metadata"]["groups"]
                if (
                    p not in plans
                    or row["kernel_revision"] != ctx.kernel_revision
                    or row["config_id"] != stable_id(asdict(p))
                    or outcome["status"] != "ok"
                    or outcome["metadata"].get("checked") is not True
                ):
                    continue
                select({p: groups})
                if outcome["median_ms"] != median(map(median, groups)) or outcome[
                    "timings_ms"
                ] != [x for g in groups for x in g]:
                    continue
                sessions.setdefault(row["session_id"], {})[p] = groups
            except (KeyError, TypeError, ValueError):
                continue
        for batch in sessions.values():
            if len(batch) == len(plans):
                return result(batch, "cache", 0)
        if measure is None:
            raise PreparedCacheMiss("No complete measured prepared-SiTU search")
        sid = store.start_session(ctx, {"strategy": "paired"})
        batch = measure(plans)
        choice(batch)

        def outcome(p):
            g = batch[p]
            return TrialOutcome(
                "ok",
                median_ms=median(map(median, g)),
                timings_ms=[x for row in g for x in row],
                metadata={"groups": g, "checked": True},
            )

        adapter = DiscreteKernelAdapter(
            context=ctx,
            initial_config=plans[0],
            axes={
                "publication": tuple(dict.fromkeys(p.publication for p in plans)),
                "backward": tuple(dict.fromkeys(p.backward for p in plans)),
            },
            config_id_fn=lambda p: stable_id(asdict(p)),
            serialize_fn=asdict,
            deserialize_fn=lambda d: PreparedSchedule(**d),
            update_fn=lambda p, k, v: PreparedSchedule(**(asdict(p) | {k: v})),
            evaluator=outcome,
            rejection_fn=lambda p: (
                None
                if p in plans
                else ("implementation_rejected", "outside paired search")
            ),
        )
        for i, p in enumerate(plans):
            obs = evaluate_proposal(
                adapter, Proposal(p, "paired"), session_id=sid, sequence=i
            )
            if not obs.successful:
                raise RuntimeError(obs.outcome.error)
            store.record_observation(obs)
        r = result(batch, sid, len(plans))
        store.finish_session(
            sid, {"winner": asdict(r.config), "decision": r.winner_decision}
        )
        return r


def tune_situ_prepared(workload, *, recipe, output_dir, measure=None):
    """Run a checked paired campaign once, or require a cache hit without measure."""
    plans = workload.candidates()
    if not recipe or torch.cuda.is_current_stream_capturing():
        raise ValueError("Expected a versioned recipe outside graph capture")
    device = DeviceFingerprint.current()
    if device.capability != (12, 0) or not device.uuid:
        raise ValueError("This experimental search requires an identified SM120 GPU")
    ctx = KernelContext(
        "situ_prepared_update",
        1,
        {
            **asdict(workload),
            "recipe": recipe,
            "phase": "training_update",
            "weights": "directional_46_delayed_768",
            "rotation": 16,
            "execution": "inductor_cuda_graph",
            "schedules": [asdict(p) for p in plans],
        },
        device=device.as_dict(),
    )
    with torch.random.fork_rng(devices=[device.device_index]):
        return _search(ctx, plans, JsonlTuningStore(output_dir), measure)


def resolve_prepared_schedule(workload, *, recipe, output_dir):
    """Use a measured winner or the incumbent without launching training trials.

    The second return value is True only for a complete measured cache hit.
    An incumbent has no timing and is never published to the journal. Call
    tune_situ_prepared with a measure callback to commission a real search.
    """
    try:
        result = tune_situ_prepared(workload, recipe=recipe, output_dir=output_dir)
    except PreparedCacheMiss:
        return workload.candidates()[0], False
    return result.config, True
