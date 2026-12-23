"""Choose distinct legal schedules before adaptive search. No winner or timing is imported."""

import math
import time
from collections import Counter
from dataclasses import replace

from ._opening_features import (
    EXPERT,
    MLP,
    ROUTE,
    encoded,
    example,
    features,
    predict,
    shape,
)
from ._opening_moves import applicable, backward, flatten, forward, transition
from .core import Proposal


def distance(ctx, item):
    w, other = ctx.workload, item["w"]
    if w.get("backward_state", "recompute") != other.get("backward_state", "recompute"):
        return math.inf
    left, right = (shape(ctx.family, x)[1:] for x in (w, other))
    gaps = [abs(math.log2(a / b)) for a, b in zip(left, right, strict=True)]
    return (
        max(gaps)
        + sum(gaps) / len(gaps)
        + abs(math.log2(item["sm"] / ctx.device["multiprocessor_count"]))
    )


def signature(family, c):
    """Group similar active data paths, retaining distinct IDs for timing."""
    if family == ROUTE:
        return (
            c.flat_row_backend,
            c.qb_backend,
            c.metadata_backend,
            c.flat_column_shards_forward,
            c.flat_column_shards_backward,
            c.quota_cache_items,
            c.quota_early_exit,
        )
    if family == EXPERT:
        p = c.prepared
        return (
            c.family,
            p.forward_engine,
            p.backward_preparation,
            p.input_preparation,
            p.dy_preparation,
            p.route_gradient_epilogue,
            c.movement_threads,
            p.gate_dw.mma_schedule,
            p.down_dw.mma_schedule,
        )
    return (
        c.gate_backend,
        c.down_backend,
        c.recompute_backend,
        c.backward_recompute,
        c.gate_backward.dw.split_reduction,
        c.down_backward.dw.split_reduction,
        c.gate_backward.dx.gemm.mma_schedule,
        c.down_backward.dx.gemm.mma_schedule,
    )


def routing_probes(parent):
    """Keep the forward reduction fixed in one member of each contrast."""
    for depth in (8, 16, 32, 64):
        cfg = replace(
            parent,
            segmented_quotas=True,
            quota_early_exit=True,
            quota_cache_items=8,
            metadata_backend="cute",
            qb_backend="native_warp",
            flat_column_shards_backward=depth,
        )
        yield "backward", cfg
        for backend in ("warp", "warp_cached"):
            yield (
                "columns",
                replace(
                    cfg, flat_row_backend=backend, flat_column_shards_forward=depth
                ),
            )


def coupled(a, parents, rules):
    """Transfer entire verified pairs/triples to compatible new parents.

    Also test complementary disjoint transitions. Check both sets of active
    changes after canonicalization. Neither transfer nor composition inherits
    the verification result of its sources.
    """
    for parent in parents:
        raw = a.serialize(parent)
        fields = flatten(a.context.family, raw)
        accepted = []
        for _, rule in rules:
            config = transition(a, raw, fields, rule)
            if config is None:
                continue
            yield parent, config, (rule["id"],)
            for prior in accepted[:3]:
                if not prior["changes"].keys().isdisjoint(rule["changes"]):
                    continue
                joint = dict(rule, changes={**prior["changes"], **rule["changes"]})
                both = transition(a, raw, fields, joint)
                if both is not None:
                    yield parent, both, (prior["id"], rule["id"])
            accepted.append(rule)
            if len(accepted) == 5:
                break


def plan(tuner, model, library):
    started = time.monotonic()
    a = tuner.adapter
    ctx, family = a.context, a.context.family
    context = ctx.as_dict()
    if family not in (EXPERT, MLP, ROUTE) or ctx.workload.get("phase") != "train":
        raise ValueError("unsupported quality panel")
    rules = applicable(ctx, library, transfer=True)
    initial = a.initial_config
    counts = Counter()
    proposals = {}
    scores = {}
    seen = {a.config_id(initial)}

    def add(c, role, *, parent=None, rule=(), prior=0.0, original=None):
        counts["raw"] += 1
        if family == EXPERT and (
            c.training_state != initial.training_state
            or c.family != "grouped_prepared"
            or c.prepared.forward_engine == "onchip"
            or c.prepared.active_prefix
        ):
            counts["incompatible"] += 1
            return
        if family == MLP and any(
            getattr(c, side).dw.backend == "cublas_bf16"
            for side in ("gate_backward", "down_backward")
        ):
            counts["incompatible"] += 1
            return
        if a.rejection(c) is not None:
            counts["illegal"] += 1
            return
        cid = a.config_id(c)
        if cid in seen or cid in proposals:
            counts["duplicate"] += 1
            return
        raw = a.serialize(c)
        quality = predict(model["rank"][family], example(context, raw))
        probability = 0.0
        if parent is not None:
            x = encoded(features(context, raw, a.serialize(parent)))
            probability = predict(model["mutation"], x)
        scores[cid] = quality + 0.2 * probability + prior
        proposal = original or Proposal(
            c,
            "quality_coverage",
            metadata={
                "probe": role,
                "rule": "+".join(rule) or None,
                "transfer": bool(rule),
                "source_config": a.config_id(parent) if parent is not None else None,
            },
        )
        proposals[cid] = (role, signature(family, c), proposal)

    controls = list(tuner.coverage_proposals)
    for p in controls:
        add(p.config, "control", original=p)
    donors = []
    for item in sorted(model["donors"][family], key=lambda d: distance(ctx, d)):
        gap = distance(ctx, item)
        if gap > 3.5 or len(donors) >= 8:
            break
        try:
            c = a.deserialize(item["config"])
            # Older schema versions and shape-dependent workspace layouts
            # must pass the current adapter including its inverse mapping.
            if a.config_id(a.deserialize(a.serialize(c))) != a.config_id(c):
                continue
        except (ValueError, TypeError, KeyError, AttributeError):
            counts["schema"] += 1
            continue
        prev = len(proposals)
        add(c, "donor", prior=0.08 / (1 + gap))
        if len(proposals) > prev:
            donors.append(c)
    anchors = [p.config for p in controls[:3] if not a.rejection(p.config)]
    if family == MLP:
        for c in (anchors + donors)[:4]:
            for role in (
                "gate_dw",
                "down_dw",
                "gate_dx",
                "down_dx",
                "gate_forward",
                "down_forward",
            ):
                moves = (
                    forward(c, role, donors)
                    if role.endswith("forward")
                    else backward(c, role, donors, ctx.workload["m"])
                )
                for _, new in moves:
                    add(new, role, parent=c)
    else:
        for parent, c, ids in coupled(a, [initial, *anchors, *donors[:3]], rules):
            add(c, "pair" if len(ids) == 1 else "composition", parent=parent, rule=ids)
        if family == ROUTE:
            for parent in [initial, *anchors[:2]]:
                for role, c in routing_probes(parent):
                    add(a.deserialize(a.serialize(c)), role, parent=parent)

    # Protect independent controls against unreliable rankings. Afterwards
    # alternate whole schedules, coupled changes and individual kernel roles.
    selected = []
    paths = Counter()

    def take(cid):
        role, path, p = proposals.pop(cid)
        paths[path] += 1
        selected.append((cid, role, p))

    keep = {MLP: 2, EXPERT: 3, ROUTE: 3}[family]
    for p in controls[:keep]:
        cid = a.config_id(p.config)
        if cid in proposals:
            take(cid)
    roles = {
        MLP: (
            "donor",
            "gate_dw",
            "down_dw",
            "gate_dx",
            "down_dx",
            "gate_forward",
            "down_forward",
        ),
        EXPERT: ("donor", "pair", "donor", "composition", "control"),
        ROUTE: ("donor", "backward", "pair", "columns", "composition"),
    }[family]

    def best(keys):
        return max(keys, key=lambda cid: scores[cid] - 0.08 * paths[proposals[cid][1]])

    for role in roles:
        keys = [cid for cid, (tag, _, _) in proposals.items() if tag == role]
        if keys:
            take(best(keys))
    while len(selected) < 10 and proposals:
        take(best(proposals))
    tuner.coverage_proposals = tuple(p for _, _, p in selected)
    return {
        "counts": dict(counts),
        "legal": len(scores),
        "rules": len(rules),
        "selected": [
            {
                "cid": cid,
                "role": role,
                "score": scores[cid],
                "rule": p.metadata.get("rule"),
            }
            for cid, role, p in selected
        ],
        "seconds": time.monotonic() - started,
    }
