"""CPU features and tree inference shared by the training harness and runtime."""

import math

MLP = "mxfp8_recompute_mlp"
EXPERT = "mxfp8_balanced_experts"
ROUTE = "balanced_routing"


def leaves(config, prefix=""):
    if isinstance(config, dict):
        for k, v in config.items():
            yield from leaves(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(config, (tuple, list)):
        for i, v in enumerate(config):
            yield from leaves(v, f"{prefix}[{i}]")
    elif config is not None:
        yield prefix, config


def features(context, config, parent=None):
    """Only facts available before compilation. Exclude device IDs and histories."""
    w = context["workload"]
    device = context["device"]
    sm = device["multiprocessor_count"]
    x = {
        "family": context["family"],
        "sms": sm,
        "memory_gib": device["total_memory"] / 2**30,
    }
    x.update(leaves(w, "work"))
    rows = w.get("tokens", w.get("m", 0))
    x["rows_per_sm"] = rows / sm
    if context["family"] == EXPERT:
        x["slots_per_sm"] = rows * w["top_k"] / sm

    def include(k, v):
        if isinstance(v, str):
            x[k + "=" + v] = 1.0
        else:
            x[k] = float(v)

    after = dict(leaves(config))
    if parent is None:
        for k, v in after.items():
            include("cfg." + k, v)
        return x
    before = dict(leaves(parent))
    changed = 0
    for k, v in before.items():
        include("parent." + k, v)
    for k in before.keys() | after.keys():
        if before.get(k) == after.get(k):
            continue
        changed += 1
        x["edit." + k] = 1
        x["group." + k.rsplit(".", 1)[0]] = 1
        a, b = before.get(k), after.get(k)
        include("from." + k, a if a is not None else "absent")
        include("to." + k, b if b is not None else "absent")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            x["delta." + k] = float(b) - float(a)
    x["changed"] = changed
    return x


def encoded(x):
    return {
        k + "=" + v if isinstance(v, str) else k: 1.0
        if isinstance(v, str)
        else float(v)
        for k, v in x.items()
    }


def predict(model, x):
    value = model["bias"]
    for tree in model["trees"]:
        i = 0
        while True:
            k, v, l, r = tree[i]
            if k is None:
                value += v
                break
            i = l if x.get(k, 0) <= v else r
    return 1 / (1 + math.exp(-value)) if model["probability"] else value


def shape(f, w):
    keys = {
        MLP: ("m", "k", "h", "o"),
        EXPERT: ("tokens", "d_model", "hidden", "experts", "top_k"),
        ROUTE: ("m", "n", "k"),
    }[f]
    return (f, *(w[k] for k in keys))


def example(ctx, config):
    x = encoded(features(ctx, config))
    w = ctx["workload"]
    sm = ctx["device"]["multiprocessor_count"]
    if ctx["family"] == ROUTE:
        for side in ("forward", "backward"):
            g = config[side]
            shards = config.get("flat_column_shards_" + side, 0)
            cols = (4 if shards else 1) * g["column_groups"]
            x[side + ".waves"] = math.ceil(w["n"] / cols) * max(1, shards) / sm
            x[side + ".rows_per_lane"] = w["m"] * cols / (g["threads"] * max(1, shards))
    elif ctx["family"] == MLP:
        for side, n in (("gate", 2 * w["h"]), ("down", w["o"])):
            k = w["k"] if side == "gate" else w["h"]
            for leg, rows in (("dw", n), ("dx", w["m"])):
                c = config.get(side + "_backward", {}).get(leg, {})
                g = c.get("gemm", {})
                if g.get("tile_m") and g.get("tile_n"):
                    waves = (
                        math.ceil(rows / g["tile_m"]) * math.ceil(k / g["tile_n"]) / sm
                    )
                    x[side + "." + leg + ".waves"] = waves * c.get("split_reduction", 1)
    return x
