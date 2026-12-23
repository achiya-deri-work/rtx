"""Fit frozen, architecture-separated proposal priors. All timings stay in their sessions."""

import argparse
import gzip
import json
import math
from pathlib import Path

from rtx.autotune._opening_features import example, shape

from .acquisition_cohort import architecture, geometries
from .quality_regret import report, summary
from .search_learning import EXPERT, MLP, ROUTE, load, write
from .search_ranker import fit, pairs, predict

FAMILIES = (MLP, EXPERT, ROUTE)


def cohort(root):
    for file in sorted(root.glob("*/*.json.gz")):
        with gzip.open(file) as stream:
            r = json.load(stream)
        if r["split"] != "train":
            continue
        rows = [dict(t, config_id=t["cid"], median_ms=t["ms"]) for t in r["records"]]
        yield {
            "rows": rows,
            "family": r["family"],
            "spec": r["spec"],
            "context": r["context"],
            "device": r["board"],
            "fold": r["split"],
            "session": file.stem,
        }


def check_split(data, plan, rules=()):
    reserved = [e["spec"] for e in plan["models"] if e["split"] == "test"]
    keys = {architecture(s) for s in reserved}
    shapes = {shape(f, w) for s in reserved for f, w in geometries(s).items()}
    if any(
        shape(rule["family"], w) in shapes for rule in rules for w in rule["positive"]
    ):
        raise ValueError("reserved workload appears in mutation evidence")
    for s in data:
        if (
            architecture(s["spec"]) in keys
            or shape(s["family"], s["context"]["workload"]) in shapes
        ):
            raise ValueError(
                "reserved architecture or workload appears in historical data"
            )


def valid(t):
    v = t["median_ms"]
    return (
        t["eligible"]
        and t["status"] == "ok"
        and not t.get("screen_only")
        and v is not None
        and 0 < v < math.inf
    )


def train(history, sources, out):
    original = load(history)
    write(out / "regret.json", report(original))
    data = [s for s in original if s["family"] in FAMILIES]
    data.extend(s for root in sources for s in cohort(root))
    check_split(
        data,
        json.loads((out / "plan.json").read_text()),
        json.loads((out / "rules.json").read_text()),
    )
    training = [s for s in data if s["fold"] == "train"]
    # One donor per workload and SM count. Never import a raw latency across shapes.
    models, donors, audit = {}, {}, {}
    for family in FAMILIES:
        examples, bank, depth = [], {}, {}
        for s in training:
            if s["family"] != family:
                continue
            ctx = s["context"]
            rows = s["rows"]
            eligible = [r for r in rows if valid(r)]
            winner = min(eligible, key=lambda r: r["median_ms"], default=None)
            for r in rows:
                # Emphasise distinctions near the measured frontier. Invalid
                # trials score zero regardless of the latency they reported.
                y = (winner["median_ms"] / r["median_ms"]) ** 8 if valid(r) else 0.0
                examples.append({"x": example(ctx, r["config"]), "y": y})
            if winner is None:
                continue
            w, sm = ctx["workload"], ctx["device"]["multiprocessor_count"]
            key = (shape(family, w), w.get("backward_state", "recompute"), sm)
            if len(eligible) > depth.get(key, 0):
                bank[key] = {"w": w, "sm": sm, "config": winner["config"]}
                depth[key] = len(eligible)
        models[family] = fit(examples, False)
        donors[family] = list(bank.values())
        audit[family] = {
            "rows": len(examples),
            "zero": sum(e["y"] == 0 for e in examples),
            "donors": len(bank),
        }
        print(family, audit[family], flush=True)
        del examples
    transitions = [p for s in training for p in pairs(s)]
    mutation = fit(transitions, True)
    audit["mutation"] = {
        "rows": len(transitions),
        "successes": sum(p["y"] for p in transitions),
    }
    audit["architectures"] = len({architecture(s["spec"]) for s in training})
    # Retrospective ranking sanity check only. The prospective 12-case panel
    # is disjoint even by physical workload.
    for f in FAMILIES:
        held = []
        for s in original:
            if (
                s["family"] != f
                or s["fold"] != "validation"
                or s["effort"] != "thorough"
            ):
                continue
            rows = s["rows"]
            ranked = sorted(
                rows,
                key=lambda r: -predict(models[f], example(s["context"], r["config"])),
            )

            def regret(order, n, reference=rows):
                times = [r["median_ms"] for r in order[:n] if valid(r)]
                if not times:
                    return None
                return 100 * (
                    min(times) / min(r["median_ms"] for r in reference if valid(r)) - 1
                )

            held.append((regret(rows, 4), regret(ranked, 4)))
        audit[f]["top_four"] = [
            summary([p[i] for p in held if p[i] is not None]) for i in (0, 1)
        ]
        audit[f]["validation_cases"] = len(held)
    write(
        out / "quality_model.json",
        {"rank": models, "mutation": mutation, "donors": donors},
    )
    write(out / "training.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    args = p.parse_args()
    train(args.history, args.sources, args.out)
