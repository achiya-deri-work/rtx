"""Check actual Sinkhorn + hard assignment before publishing an opening winner."""

import time
from dataclasses import replace

from .deployment_qualification import DeploymentQualificationError, qualify_pair
from .outcomes import TrialOutcome


def preserve_transport(seed, chosen):
    return replace(
        chosen,
        forward=seed.forward,
        flat_row_backend=seed.flat_row_backend,
        flat_column_shards_forward=seed.flat_column_shards_forward,
    )


def incumbent(adapter, controls, records):
    ids = {adapter.config_id(c) for c in controls}
    best, bound = adapter.initial_config, float("inf")
    for r in records:
        if r["config_id"] in ids:
            o = TrialOutcome.from_dict(r["outcome"])
            if o.timing_eligible and o.median_ms < bound:
                candidate = adapter.deserialize(r["config"])
                if (
                    adapter.rejection(candidate) is None
                    and adapter.config_id(candidate) == r["config_id"]
                ):
                    best, bound = candidate, o.median_ms
    return best


def guard(result, seed, adapter, evaluator, *, rounds=4, margin=0.005):
    start = time.monotonic()
    chosen = result.config
    if seed == chosen:
        return
    changes = evaluator.assignment_changes(seed, chosen)
    audit = {
        "incumbent": seed.to_dict(),
        "proposed": chosen.to_dict(),
        "changes": changes,
    }
    if any(changes):
        repaired = preserve_transport(seed, chosen)
        if adapter.rejection(repaired) is not None or any(
            evaluator.assignment_changes(seed, repaired)
        ):
            repaired = seed
        audit["challenger"] = repaired.to_dict()
        try:
            if repaired == seed:
                outcome = evaluator.evaluate(seed)
                selected = seed
                decision = {
                    "promoted": False,
                    "timing_fallback": not outcome.timing_eligible,
                    "median_ms": outcome.median_ms,
                    "control": outcome.as_dict(),
                }
                if not outcome.successful:
                    raise DeploymentQualificationError(
                        {"failures": [outcome.as_dict()]}
                    )
            else:
                selected, decision = qualify_pair(
                    seed,
                    repaired,
                    evaluator.evaluate,
                    rounds=max(4, rounds),
                    margin=max(0.005, margin),
                )
        except DeploymentQualificationError as exc:
            if any(
                f["status"] != "timing_ineligible" for f in exc.decision["failures"]
            ):
                raise
            selected = seed
            decision = dict(exc.decision, median_ms=float("inf"), timing_fallback=True)
        audit.update(decision)
        result.config, result.median_ms = selected, decision["median_ms"]
        reason = (
            "transport_requalified"
            if decision["promoted"]
            else "deployment_incumbent_retained"
        )
        if decision["timing_fallback"]:
            result.tuning_evidence = {
                **(result.tuning_evidence or {}),
                "timing_fallback": True,
            }
            reason = "deployment_timing_fallback"
        result.winner_decision = {
            "config_id": adapter.config_id(selected),
            "median_ms": result.median_ms,
            "reason": reason,
            "search_decision": result.winner_decision,
        }
    audit["elapsed_s"] = time.monotonic() - start
    result.elapsed_s += audit["elapsed_s"]
    result.winner_decision = {
        "config_id": adapter.config_id(result.config),
        "median_ms": result.median_ms,
        "reason": "eligible_minimum",
        **(result.winner_decision or {}),
        "assignment_guard": audit,
    }
    result.tuning_evidence = {
        **(result.tuning_evidence or {}),
        "winner_decision": result.winner_decision,
    }
