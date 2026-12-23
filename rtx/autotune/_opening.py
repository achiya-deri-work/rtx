"""Bounded proposal ranking on qualified training workloads, only on a cache miss."""

import gzip
import hashlib
import json
import warnings
from dataclasses import replace
from functools import lru_cache
from importlib.resources import files

from ._opening_features import EXPERT, MLP, ROUTE
from .core import stable_id

DIGEST = "e55efc62cddb9658c3b2f44c6dce50c539116a9bf96aff305d6a048976116683"


@lru_cache(maxsize=1)
def _artifact():
    raw = (
        files(__package__)
        .joinpath("artifacts", "ffn", "opening_v1.json.gz")
        .read_bytes()
    )
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("invalid opening artifact")
    return json.loads(gzip.decompress(raw))


def device_supported(device):
    return (
        device.get("name") == "NVIDIA GeForce RTX 5090"
        and device.get("multiprocessor_count") == 170
        and tuple(device.get("capability", ())) == (12, 0)
    )


def supported(ctx, policy, *, portfolio_only=False):
    w = ctx.workload
    if (
        w.get("phase") != "train"
        or policy.max_trials < 16
        or policy.search_schedule != "progressive"
        or policy.candidate_mix != "mixed"
        or not policy.region_coverage
        or not policy.grouped_mutations
        or policy.prior_artifact
        or policy.predictor_artifact
        or policy.retrieval_trials is not None
        or policy.ranked_opening_trials
        or policy.exploration_trials != 1
        or policy.baseline_trials
        or policy.initial_neighborhood_trials
        or (not portfolio_only and not device_supported(ctx.device))
        or (portfolio_only and tuple(ctx.device.get("capability", ())) != (12, 0))
    ):
        return False
    if ctx.family == MLP:
        return (
            w["precision"] == "mxfp8"
            and w["activation"] == "silu"
            and w.get("silu_math") == "division"
            and w["o"] == w["k"]
            and (portfolio_only or w["h"] >= w["k"])
            and w.get("backward_state", "recompute") in ("recompute", "mxfp8")
        )
    if ctx.family == EXPERT:
        batch = ctx.tags.get("batch_contract") or {}
        return (
            not policy.allow_saved_moe
            and batch.get("layout") == "regular"
            and batch.get("sequences") == 1
            and w["experts"] <= 128
            and w["top_k"] <= 8
        )
    if ctx.family == ROUTE:
        return (
            ctx.tags.get("workload", {}).get("real_tokens") == w["m"]
            and w["n"] <= 128
            and w["k"] <= 8
        )
    return False


def apply(tuner, policy):
    if not policy.hierarchical_search:
        return _rank(tuner, policy)
    from ._hierarchy import install

    a = tuner.adapter
    ctx = a.context
    # Use the same starting portfolio on progressive budget extensions.
    fixed = replace(policy, max_trials=16)
    if (
        policy.max_trials < 8
        or not supported(ctx, fixed, portfolio_only=True)
        or (
            ctx.family == EXPERT
            and (
                a.initial_config.training_state != "recompute"
                or a.initial_config.prepared.active_prefix
            )
        )
    ):
        return _rank(tuner, policy)
    ordinary = tuner.coverage_proposals
    return install(tuner, ordinary, _rank(tuner, fixed))


def _rank(tuner, policy):
    a = tuner.adapter
    ctx = a.context
    if not tuner.coverage_proposals:
        return None
    # A budget extension must continue the journal's existing sequence.
    # Only a *fresh* quick search uses the ordinary prefix unconditionally.
    quick = policy.max_trials < 16
    if not supported(ctx, replace(policy, max_trials=16) if quick else policy):
        return None
    previous = None
    if tuner.resume and tuner.checkpoint_key:
        for record in tuner.store.records(ctx):
            if record.get("strategy") != "final_challenger":
                previous = (
                    record.get("metadata", {}).get("search_checkpoint", {}).get("key")
                )
    if previous == tuner.checkpoint_key or (quick and not previous):
        return None
    if ctx.family == EXPERT and (
        a.initial_config.training_state != "recompute"
        or a.initial_config.prepared.active_prefix
    ):
        return None
    from ._opening_plan import plan

    try:
        data = _artifact()
    except (OSError, ValueError) as exc:
        warnings.warn(
            f"Using ordinary search coverage because {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    original = tuner.coverage_proposals
    report = plan(tuner, data["model"], data["rules"])
    if not tuner.coverage_proposals:
        tuner.coverage_proposals = original
        return None
    w = ctx.workload
    if ctx.family == MLP and w["m"] * w["k"] >= 2**24 and not w.get("backward_state"):
        # Change only the cold search seed. The outer paired deployment
        # qualification retains the original incumbent.
        first = tuner.coverage_proposals[0]
        c = first.config
        if (
            first.strategy == "structural"
            and c.gate_backend == c.down_backend == "prequant"
            and c.down_gemm.mma_schedule == "pingpong"
        ):
            tuner.initial_fallback = a.initial_config
            tuner.adapter = replace(a, initial_config=c)
            tuner.coverage_proposals = tuner.coverage_proposals[1:]
    report["initial"] = a.config_id(tuner.adapter.initial_config)
    tuner.checkpoint_key = stable_id(
        {
            "base": tuner.checkpoint_key,
            "opening": DIGEST,
            "initial": report["initial"],
            "order": [r["cid"] for r in report["selected"]],
        }
    )
    tuner.opening_evidence = {
        "digest": DIGEST,
        "initial": report["initial"],
        "legal": report["legal"],
        "candidates": [row["cid"] for row in report["selected"]],
    }
    return report
