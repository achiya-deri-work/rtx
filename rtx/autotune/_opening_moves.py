"""Construct complete dense schedules and transfer canonical sparse transitions."""

import hashlib
import math
from copy import deepcopy
from dataclasses import replace

from ..configs.pingpong import pingpong_config, pingpong_glu_config
from ._opening_features import EXPERT, ROUTE


def _fields(obj, prefix=""):
    for key, value in obj.items():
        if isinstance(value, dict):
            yield from _fields(value, prefix + key + ".")
        else:
            yield prefix + key, value


def routing_fields(config):
    # See routing.make_routing_adapter.serialize. A transition back to a
    # default is an edit even though the field disappears from the journal.
    return {
        "flat_row_backend": "cta",
        "flat_column_shards_forward": 0,
        "flat_column_shards_backward": 0,
        **dict(_fields(config)),
    }


def flatten(family, raw):
    return routing_fields(raw) if family == ROUTE else dict(_fields(raw))


def transition(a, raw, fields, rule):
    # Apply the entire measured transition atomically. Some coordinates become
    # active only after another change and are elided from canonical payloads.
    changes = rule["changes"]
    if any(fields.get(k) != old for k, (old, _) in changes.items()):
        return None
    value = deepcopy(raw)
    try:
        for k, (_, new) in changes.items():
            if rule["family"] == ROUTE and new not in a.axes.get(k, ()):
                return None
            *parts, leaf = k.split(".")
            parent = value
            for part in parts:
                parent = parent[part]
            parent[leaf] = new
        candidate = a.deserialize(value)
        if a.rejection(candidate) is not None:
            return None
        actual = flatten(rule["family"], a.serialize(candidate))
        if actual != {**fields, **{k: v[1] for k, v in changes.items()}}:
            return None
        return candidate
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def applicable(context, rules, *, transfer=False):
    f = context.family
    w = context.workload
    if w.get("phase") != "train" or f not in (EXPERT, ROUTE):
        return []
    if tuple(context.device.get("capability", ())) != (12, 0):
        return []
    board = hashlib.sha256(str(context.device.get("uuid", "")).encode()).hexdigest()[
        :16
    ]
    dims = (
        ("m", "n", "k")
        if f == ROUTE
        else ("capacity", "d_model", "hidden", "experts", "top_k")
    )
    ranked = []
    for rule in rules:
        if rule["family"] != f:
            continue
        local = board == rule["board"]
        if not local and not transfer:
            continue
        distance = min(
            max(abs(math.log2(w[k] / shape[k])) for k in dims)
            for shape in rule["positive"]
        )
        if distance > 2:
            continue
        score = (
            len(rule["positive"]) >= 2,
            local,
            -distance,
            len(rule["positive"]) / rule["attempted"],
            rule["strong"],
        )
        ranked.append((score, rule))
    return sorted(ranked, key=lambda x: x[0], reverse=True)


def forward(c, role, donors):
    gate = role == "gate_forward"
    if (c.gate_backend if gate else c.down_backend) != "prequant":
        return
    current = c.gate_prequant.gemm if gate else c.down_gemm
    layout = current.scale_layout

    def put(g):
        return (
            replace(c, gate_prequant=replace(c.gate_prequant, gemm=g))
            if gate
            else replace(c, down_gemm=g)
        )

    if layout in ("mma128", "row_major"):
        if gate:
            yield (
                "pingpong",
                put(
                    pingpong_glu_config(
                        layout=layout, silu_math=c.gate_up.glu_silu_math
                    )
                ),
            )
        else:
            for raster, swizzle in (("n", 1), ("m", 1), ("n", 2)):
                yield (
                    f"pingpong.{raster}{swizzle}",
                    put(pingpong_config(layout=layout, raster=raster, swizzle=swizzle)),
                )
    # Use a complete measured donor to exit the rigid ping-pong family.
    for d in donors:
        if (d.gate_backend if gate else d.down_backend) != "prequant":
            continue
        g = d.gate_prequant.gemm if gate else d.down_gemm
        if (
            g.scale_layout == layout
            and (not gate or g.scale_rounding == current.scale_rounding)
            and g.mma_schedule != "pingpong"
        ):
            yield "conventional", put(g)


def backward(c, role, donors, m):
    from rtx._mlp_schedules import split_weight_gradient

    side, leg = role.split("_")
    key = side + "_backward"
    plan = getattr(c, key)
    original = getattr(plan, leg)
    if original.backend != "decomposed":
        return

    def with_leg(new):
        return replace(c, **{key: replace(plan, **{leg: new})})

    layout = original.gemm.scale_layout
    if leg == "dw":
        for n in (1, 2, 4, 8, 16):
            if n == original.split_reduction or n * original.gemm.tile_k > m:
                continue
            split = split_weight_gradient(plan, m, n)
            yield f"split{n}", replace(c, **{key: split})
    if layout in ("mma128", "row_major"):
        for raster, swizzle in (("n", 1), ("m", 1), ("n", 2)):
            base = split_weight_gradient(plan, m, 1).dw if leg == "dw" else original
            yield (
                f"pingpong.{raster}{swizzle}",
                with_leg(
                    replace(
                        base,
                        gemm=pingpong_config(
                            layout=layout, raster=raster, swizzle=swizzle
                        ),
                    )
                ),
            )
    for d in donors:
        other = getattr(getattr(d, key), leg)
        if (
            other.backend == "decomposed"
            and other.gemm.scale_layout == layout
            and other.gemm.mma_schedule != "pingpong"
        ):
            yield "conventional", with_leg(replace(original, gemm=other.gemm))
    if original.gemm.mma_schedule != "pingpong":
        for stages, owner in (
            (2, "producer"),
            (2, "consumers"),
            (3, "producer"),
            (1, "producer"),
        ):
            yield (
                f"pipeline.{stages}.{owner}",
                with_leg(
                    replace(
                        original,
                        gemm=replace(original.gemm, stages=stages, scale_role=owner),
                    )
                ),
            )
