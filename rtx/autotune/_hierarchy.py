"""Progressive FFN search. A backend is an execution path, never a precision policy."""

from collections import Counter
from dataclasses import replace

from ._opening_features import EXPERT, MLP, ROUTE
from .core import Proposal, stable_id


def backend(family, c):
    if family == MLP:
        return c.gate_backend, c.down_backend
    if family == EXPERT:
        if c.family == "grouped_prepared":
            return c.family, c.prepared.forward_engine, c.prepared.input_preparation
        return (c.family,)
    if family == ROUTE:
        return c.metadata_backend, c.qb_backend
    raise ValueError(family)


def deferred(family, c):
    # Mirror MoEFamilySearch. On-chip expert trials start after eight attempts.
    return family == EXPERT and (
        c.family == "grouped_onchip"
        or (c.family == "grouped_prepared" and c.prepared.forward_engine == "onchip")
    )


def compatible(family, c, initial):
    if family == MLP:
        return all(
            getattr(c, side).dw.backend != "cublas_bf16"
            for side in ("gate_backward", "down_backward")
        )
    if family == EXPERT:
        return c.training_state == initial.training_state and (
            c.family != "grouped_prepared" or not c.prepared.active_prefix
        )
    return True


def representatives(a, proposals, seeds):
    """First legal, distinct portfolio representative per path, ranked controls first."""
    family = a.context.family
    initial = a.initial_config
    seen = {backend(family, initial)}
    front, later = [], []
    for p in proposals:
        key = backend(family, p.config)
        if (
            key not in seen
            and compatible(family, p.config, initial)
            and not a.rejection(p.config)
        ):
            seen.add(key)
            (later if deferred(family, p.config) else front).append(p)
    for c in seeds:
        key = backend(family, c)
        if key in seen or not compatible(family, c, initial) or a.rejection(c):
            continue
        # The adapter may canonicalize inactive fields. Require a real,
        # serializable backend change and a valid cache round-trip.
        try:
            copy = a.deserialize(a.serialize(c))
        except (TypeError, ValueError, KeyError):
            continue
        if (
            backend(family, copy) != key
            or a.config_id(copy) != a.config_id(c)
            or a.rejection(copy)
        ):
            continue
        seen.add(key)
        (later if deferred(family, c) else front).append(Proposal(c, "structural"))
    return front, later


def saved_controls(a, ranked):
    """Compare packing and split reduction on the same saved-MLP schedule."""
    split = "gate_backward.dw_split_count"
    pack = "saved_vector_pack"
    if pack not in a.axes or split not in a.axes:
        return
    for p in ranked:
        c = p.config
        if (
            p.metadata.get("probe") != "gate_dw"
            or not c.saved_gate_quant
            or not c.saved_reblock
            or backend(MLP, c) != ("prequant", "prequant")
        ):
            continue
        direct = a.update_fn(c, split, 1)
        for role, candidate in (
            ("saved_pack_direct", a.update_fn(direct, pack, "both")),
            ("saved_direct", direct),
            ("saved_pack", a.update_fn(c, pack, "both")),
        ):
            yield Proposal(
                candidate,
                "quality_coverage",
                parent_config_id=a.config_id(c),
                metadata={"probe": role},
            )
        return


def routing_controls(a, ranked):
    """Compare cached column ownership for each direction and their combination."""
    from ..routing import _flat_cached_items

    for p in ranked:
        c = p.config
        if (
            p.metadata.get("probe") != "composition"
            or c.metadata_backend != "cute"
            or c.flat_row_backend != "warp_cached"
            or not c.flat_column_shards_backward
            or a.rejection(c)
        ):
            continue
        yield p
        # Retain sharding and the new forward order. Reuse the seed's legal
        # thread/column grouping, which may make the backward tile cacheable.
        seed = a.initial_config.backward
        sibling = replace(
            c,
            backward=replace(
                c.backward, threads=seed.threads, column_groups=seed.column_groups
            ),
        )
        sibling = a.deserialize(a.serialize(sibling))
        pair = [(c, "cached_forward")]
        if (
            sibling.flat_row_backend == c.flat_row_backend
            and a.config_id(sibling) != a.config_id(c)
            and not a.rejection(sibling)
        ):
            yield Proposal(
                sibling,
                "quality_coverage",
                parent_config_id=a.config_id(c),
                metadata={"probe": "cached_backward"},
            )
            pair.append((sibling, "cached_joint"))
        # On a narrow column tile, doubling both dimensions preserves the
        # number of rows per lane while widening adjacent column accesses.
        f = c.forward
        if (
            2 * f.threads in a.axes["forward.threads"]
            and 2 * f.column_groups in a.axes["forward.column_groups"]
            and _flat_cached_items(
                a.context.workload["m"],
                f.threads,
                f.column_groups,
                c.flat_column_shards_forward,
            )
        ):
            wide = replace(f, threads=2 * f.threads, column_groups=2 * f.column_groups)
            for parent, role in pair:
                candidate = replace(parent, forward=wide)
                if not a.rejection(candidate):
                    yield Proposal(
                        candidate,
                        "quality_coverage",
                        parent_config_id=a.config_id(parent),
                        metadata={"probe": role},
                    )
        return


def portfolio(tuner, ordinary):
    a = tuner.adapter
    family = a.context.family
    seeds = list(getattr(tuner, "backend_candidates", ()))
    if family == ROUTE:
        from .routing import structural_seeds

        seeds.extend(structural_seeds(a.initial_config))
    if family == EXPERT:
        seeds.extend(getattr(tuner.strategies.get("structural"), "pool", ()))
    ranked = list(tuner.coverage_proposals)
    front, later = representatives(a, [*ranked, *ordinary], seeds)
    if family == MLP:
        ranked[4:4] = list(saved_controls(a, ranked))
    result = []
    seen = {a.config_id(a.initial_config)}

    def add(p, role):
        cid = a.config_id(p.config)
        if (
            cid in seen
            or a.rejection(p.config)
            or not compatible(family, p.config, a.initial_config)
        ):
            return
        seen.add(cid)
        result.append(
            replace(
                p,
                metadata={
                    **p.metadata,
                    "backend": backend(family, p.config),
                    "backend_role": role,
                },
            )
        )

    ranked_route = family == ROUTE and any(
        p.strategy == "quality_coverage" for p in ranked
    )
    if ranked_route:
        # Match the deployment guard's original controls. A structural-only
        # backend must not displace the ranked path and its paired comparison.
        for p in ordinary[:3]:
            add(p, "control")
        for p in routing_controls(a, ranked):
            add(p, "control")
    for p in front:
        if not ranked_route or p.strategy != "structural":
            add(p, "representative")
    # Preserve the existing learned alternatives after the first sweep.
    for p in [*ranked, *ordinary]:
        if not deferred(family, p.config):
            add(p, "refine")
    if ranked_route:
        for p in front:
            if p.strategy == "structural":
                add(p, "reserve")
    for p in later:
        add(p, "deferred")
    return result


def reorder(family, pending, history):
    """Recompute from journaled trials only. Never assign a timing to a screen."""
    rows = history.current
    cost = {}
    counts = Counter()
    for o in rows:
        key = backend(family, o.config)
        counts[key] += 1
        if o.outcome.timing_eligible:
            cost[key] = min(cost.get(key, float("inf")), o.score)
    fastest = min(cost.values(), default=None)

    def rank(p):
        role = p.metadata.get("backend_role")
        key = backend(family, p.config)
        if role == "reserve":
            return (6, 0)
        if role in ("representative", "control"):
            return (0, 0)
        if role == "deferred":
            return (1 if len(rows) >= 8 else 6, 0)
        if fastest is None:
            return (2, 0)
        if key not in cost:
            return (4 if counts[key] else 3, 0)
        # Balance paths within 3% of the best. Keep the learned order
        # within each path, and postpone slower ones without banning them.
        ratio = cost[key] / fastest
        return (2, counts[key]) if ratio <= 1.03 else (5, ratio)

    return sorted(pending, key=rank)


def install(tuner, ordinary, report):
    a = tuner.adapter
    opening = portfolio(tuner, ordinary)
    if not opening:
        return report
    tuner.coverage_proposals = tuple(opening)
    from ._conditional import DIGEST, prior

    group = tuner.strategies.get("grouped_mutation")
    if group is not None:
        prior()
        getattr(group, "inner", group).conditional = True
    from .strategies import CoordinateLocalSearch, RandomSearch

    for arm in tuner.strategies.values():
        inner = getattr(arm, "inner", arm)
        if isinstance(inner, (RandomSearch, CoordinateLocalSearch)):
            inner.stable_parents = True
    tuner.backend_search = True
    ids = [a.config_id(p.config) for p in opening]
    tuner.checkpoint_key = stable_id(
        {
            "base": tuner.checkpoint_key,
            "hierarchy": 4 if a.context.family == ROUTE else 3,
            "conditional": DIGEST,
            "order": ids,
        }
    )
    evidence = {
        "hierarchy": 4 if a.context.family == ROUTE else 3,
        "conditional": DIGEST,
        "candidates": ids,
        "paths": [p.metadata["backend"] for p in opening],
        "roles": [p.metadata["backend_role"] for p in opening],
    }
    tuner.opening_evidence = {**(tuner.opening_evidence or {}), **evidence}
    return {**(report or {}), "backend_search": evidence}


def plateau(rows, workload):
    """Require two close controls and a long plateau, outside short/narrow regimes."""
    n = len(rows)
    if n < 48 or n % 8 or workload.get("tokens", workload.get("m", 0)) < 4096:
        return False
    if "h" in workload and workload["h"] < workload["k"]:
        return False
    earlier = [o.score for o in rows[:-16] if o.outcome.timing_eligible]
    recent = [o.score for o in rows[-16:] if o.outcome.timing_eligible]
    if len(earlier) < 6 or len(recent) < 4:
        return False
    best = min(earlier + recent)
    return (
        min(earlier) < 1.005 * best
        and sum(score <= 1.005 * best for score in earlier + recent) >= 2
    )


def affordable(config, seconds, history, workload):
    """Protect short searches from cold cooperative builds and dominated hybrids."""
    path = backend(MLP, config)
    if path[0] == "cooperative_prequant":
        # The wide cold compile exceeded even the extensive preset.
        return seconds >= 120 and workload["m"] * workload["k"] < 2**24
    if seconds >= 120:
        return True
    if path[0] not in ("prequant", "onchip") or path[0] == path[1]:
        return True
    # A mixed pipeline still pays one of the expensive projections. If a
    # pure path is already far behind, spend short budgets on the leader.
    pure = {}
    screened = {}
    for o in history.current:
        key = backend(MLP, o.config)
        if key[0] != key[1]:
            continue
        if o.outcome.timing_eligible:
            pure[key] = min(pure.get(key, float("inf")), o.score)
            continue
        # A completed early exit is a rejection against a known bound.
        # It can defer hybrid probes but cannot supply a latency or win.
        m = o.outcome.metadata
        bound = m.get("incumbent_ms")
        if (
            o.outcome.successful
            and m.get("screen_only")
            and bound
            and m.get("sampling", {}).get("collection", {}).get("stationary") is True
        ):
            screened[key] = bound
    if len(pure) == 1 and any(
        k not in pure and min(pure.values()) <= v for k, v in screened.items()
    ):
        return False
    return len(pure) < 2 or max(pure.values()) <= 1.5 * min(pure.values())
