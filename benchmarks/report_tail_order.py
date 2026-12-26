"""Rebuild the shuffled-order comparison from matched runs and the original corpus."""

from hashlib import sha256
from itertools import product
from statistics import mean

import numpy as np

from . import report_tail_horizon as base
from . import tail_order as study

h = study.h
ARMS, SEEDS = study.ARMS, study.study.SEEDS
READOUTS = ("native", "common", "mx")
METRICS = ("loss", "accuracy")


def audit_order(seed, train, runs):
    order = study.permutation(seed)
    if len(order) != h.MAX * 16:
        raise ValueError("Incomplete training permutation")
    for n in (
        h.LIMIT,
        h.schedule("vo", seed)[h.LIMIT],
        h.schedule("pre", seed)[h.LIMIT],
        h.MAX,
    ):
        if not np.array_equal(np.sort(order[: 16 * n]), np.arange(n * 16)):
            raise ValueError("Changed examples at endpoint")
    raw = train.reshape(-1, 513)[order].astype(np.int64)
    for n, key in ((h.START, "training"), (h.LIMIT, "tokens"), (h.MAX, "full_stream")):
        expected = sha256(raw[: n * 16]).hexdigest()
        for arm in ARMS:
            r = runs[seed, arm]
            actual = r[key]["tokens"] if key == "training" else r[key]
            if actual != expected:
                raise ValueError(("Wrong shuffled tokens", n, seed, arm))
    return {
        "seed": seed,
        "order": study.ORDERS[seed],
        "examples": len(order),
        "permutation": sha256(order).hexdigest(),
        "tokens": runs[seed, "mx"]["tokens"],
        "full_stream": runs[seed, "mx"]["full_stream"],
    }


def load():
    controls = base.load()
    base.audit_data(controls)
    tr, _, _ = h.split(np.load(h.job.TOKENS, mmap_mode="r"))
    runs = {(s, a): study.read(a, s) for s, a in product(SEEDS, ARMS)}
    audits = []
    for s in SEEDS:
        audits.append(audit_order(s, tr, runs))
        for a in ARMS:
            base.compare(runs[s, "mx"], runs[s, a])
            study.study.match(runs[s, "mx"]["training"], runs[s, a]["training"])
            if len({r["state"] for r in runs[s, a]["scores"]}) != len(
                runs[s, a]["scores"]
            ):
                raise ValueError("Frozen model")
        base.aligned(runs[s, "pre"], runs[s, "vo"])
    if len({r["tokens"] for r in audits}) != len(SEEDS):
        raise ValueError("Repeated order")
    return runs, controls, audits


def window(group, label, key):
    return mean(group[n][label][key] for n in base.WINDOW)


def contrast(table, original, arm, readout, metric):
    # Matched deltas across the same model initializations.
    deltas = []
    for s in SEEDS:
        candidate = table[s, arm]
        ref = table[s, "mx"]
        delta = window(candidate, readout, metric) - window(ref, readout, metric)
        swap = window(candidate, readout, metric) - window(candidate, "native", metric)
        row = {"vs_control": delta, "vs_own_native": swap}
        if readout != "mx":
            old = window(original[s, arm], readout, metric) - window(
                original[s, "mx"], readout, metric
            )
            row["change_in_gap"] = delta - old
        deltas.append(row)
    return [
        {
            **base.effect(arm, metric, [r[name] for r in deltas]),
            "readout": readout,
            "contrast": name,
        }
        for name in deltas[0]
        if not (name == "vs_own_native" and readout == "native")
    ]


def summarize(runs, original, limits):
    pts, seeds, effects, means = [], [], [], []
    for budget in base.BUDGETS:
        groups = {k: base.series(v, budget) for k, v in runs.items()}
        old = {k: base.series(v, budget) for k, v in original.items()}
        for arm, label in product(ARMS, READOUTS):
            rows = []
            endpoint = []
            for s in SEEDS:
                g = groups[s, arm]
                for n, r in g.items():
                    pts.append(
                        {
                            "budget": budget,
                            "seed": s,
                            "arm": arm,
                            "readout": label,
                            "reference": n,
                            "step": r["step"],
                            "targets": 8192 * r["step"],
                            **r[label],
                        }
                    )
                rows.append({k: window(g, label, k) for k in METRICS})
                seeds.append(
                    {
                        "budget": budget,
                        "seed": s,
                        "arm": arm,
                        "readout": label,
                        **rows[-1],
                    }
                )
                endpoint.append(
                    {
                        "native_" + k: g[h.LIMIT][label][k]
                        - groups[s, "mx"][h.LIMIT][label][k]
                        for k in METRICS
                    }
                )
            means.append(
                {
                    "budget": budget,
                    "arm": arm,
                    "readout": label,
                    **{k: mean(r[k] for r in rows) for k in METRICS},
                    **{
                        "endpoint_" + k: v
                        if arm != "mx" and label == "native"
                        else None
                        for k, v in base.bounds(endpoint, limits).items()
                    },
                }
            )
            if arm != "mx":
                for key in METRICS:
                    for row in contrast(groups, old, arm, label, key):
                        effects.append({"budget": budget, **row})
    return {"summary": means, "seeds": seeds, "points": pts, "effects": effects}


def report():
    limits = h.batch.train.h.tail_margins.check(h.study.ROOT)
    runs, original, audits = load()
    tables = summarize(runs, original, limits)
    tables["orders"] = audits
    tables["training"] = [
        {
            "seed": s,
            "arm": a,
            **base.performance(r),
            **({"ms": None} if (s, a) in {(713, "vo"), (713, "pre")} else {}),
        }
        for (s, a), r in runs.items()
    ]
    for key, rows in tables.items():
        base.write(study.ROOT / f"{key}.csv", rows)
    for row in tables["summary"]:
        print(row)
    for row in tables["effects"]:
        if row["budget"] == "time" and row["metric"] == "loss":
            print(row)


if __name__ == "__main__":
    with h.batch.mixed.experiment():
        report()
