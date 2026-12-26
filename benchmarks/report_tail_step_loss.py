"""Validate the paired replay grid and summarize single-update held-out effects."""

import argparse
import json
from collections import defaultdict
from math import isclose, isfinite, sqrt
from statistics import correlation, mean, stdev

from . import tail_step_loss as study
from .report_nvfp4_tail import write

s = study.s
CASES = study.edges.CASES
SPLIT = ("v_dx", "qk_dx", "vo_dx")
PROBES = tuple(f"probe{i}" for i in range(study.PROBES))
SEEDS = study.study.SEEDS


def load(root):
    fingerprints = {}
    for seed in SEEDS:
        ref = s.first.policy.control(study.study.ROOT, "pre", seed)
        for n in s.STEPS:
            data = json.loads((root / f"{seed}-{n}.json").read_text())
            meta = data["meta"]
            if (meta["step"], meta["seed"], meta["source"], meta["board"]) != (
                n,
                seed,
                study.source(),
                ref["board"],
            ):
                raise ValueError("Wrong seed, version, snapshot or device")
            key = (meta["fresh"], meta["train"])
            if fingerprints.setdefault(n, key) != key:
                raise ValueError("Unmatched probe batches")
            rows = data["rows"]
            if [(r["batch"], r["draw"], r["case"]) for r in rows] != [
                (b, d, c)
                for b in range(study.BATCHES)
                for d in range(study.DRAWS)
                for c in CASES
            ]:
                raise ValueError("Incomplete paired grid")
            for i in range(0, len(rows), len(CASES)):
                group = {r["case"]: r for r in rows[i : i + len(CASES)]}
                for r in group.values():
                    if not all(isfinite(v) for k, v in r.items() if k != "case"):
                        raise ValueError("Nonfinite")
                    if (
                        r["case"].endswith(("_dx", "_dw"))
                        and r["train_loss"] != group["nv"]["train_loss"]
                    ):
                        raise ValueError("Changed training loss in backward")
                    if not isclose(
                        mean(r[p] for p in PROBES), r["actual"], abs_tol=2e-8
                    ) or not isclose(
                        r["probe_loss"] - group["nv"]["probe_loss"],
                        r["actual"],
                        abs_tol=5e-7,
                    ):
                        raise ValueError("Probe aggregation error")
                    if (r["rel_master"] == 0) != (r["case"] == "nv"):
                        raise ValueError("Missing or inactive treatment")
                    yield {"seed": seed, "step": n, **r}
    if len(set(fingerprints.values())) != len(s.STEPS):
        raise ValueError("Repeated batch")


def pair(group):
    rows = {r["case"]: r for r in group}
    for name, r in rows.items():
        ref = "split_dx" if name in SPLIT else "nv"
        out = {**r, "control": ref}
        for key in ("actual", "linear", *PROBES):
            out[key] -= rows[ref][key]
        yield out
    for mode in study.edges.MODES:
        # The joint dX and V dX share the same split control, which cancels.
        joint = rows[f"vo_{mode}"]
        one, two = rows[f"v_{mode}"], rows[f"o_{mode}"]
        out = {k: joint[k] for k in ("step", "seed", "batch", "draw")}
        for key in ("actual", "linear", *PROBES):
            out[key] = joint[key] - one[key] - two[key]
        yield {**out, "case": f"interaction_{mode}", "control": "joint - v - o"}


def groups(rows, *keys):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d.items()


def summarize(rows):
    per = []
    for (n, case, seed), g in groups(rows, "step", "case", "seed"):
        probes = [mean(r[k] for r in g) for k in PROBES]
        draw_diff = [
            (pair[0]["actual"] - pair[1]["actual"]) for _, pair in groups(g, "batch")
        ]
        bmeans = [mean(v["actual"] for v in b) for _, b in groups(g, "batch")]
        per.append(
            {
                "step": n,
                "case": case,
                "seed": seed,
                "control": g[0]["control"],
                "actual": mean(bmeans),
                "linear": mean(r["linear"] for r in g),
                "draw_sd": sqrt(mean(x * x for x in draw_diff) / 2),
                "batch_sd": stdev(bmeans),
                "probe_sd": stdev(probes),
                "better_batches": sum(v < 0 for v in bmeans),
                "rel_master_vs_native": mean(r["rel_master"] for r in g)
                if "rel_master" in g[0]
                else None,
                "rel_visible_vs_native": mean(r["rel_visible"] for r in g)
                if "rel_visible" in g[0]
                else None,
            }
        )
    summary = []
    for (n, case), g in groups(per, "step", "case"):
        vals = [r["actual"] for r in g]
        mu = mean(vals)
        radius = 3.182446305 * stdev(vals) / sqrt(len(g))
        out = {
            "step": n,
            "case": case,
            "control": g[0]["control"],
            "actual": mu,
            "lo": mu - radius,
            "hi": mu + radius,
            "lower": sum(x < 0 for x in vals),
        }
        for key in (
            "linear",
            "draw_sd",
            "batch_sd",
            "probe_sd",
            "rel_master_vs_native",
            "rel_visible_vs_native",
        ):
            out[key] = mean(r[key] for r in g) if g[0][key] is not None else None
        summary.append(out)
    return per, summary


def report(root):
    rows = list(load(root))
    paired = [
        v for _, g in groups(rows, "step", "seed", "batch", "draw") for v in pair(g)
    ]
    per, summary = summarize(paired)
    diag = []
    for (n, case), g in groups(paired, "step", "case"):
        if case == "nv":
            continue
        a = [r["actual"] for r in g]
        b = [r["linear"] for r in g]
        diag.append(
            {
                "step": n,
                "case": case,
                "n": len(g),
                "correlation": correlation(a, b) if stdev(a) * stdev(b) else None,
                "same_sign": mean((x * y) > 0 for x, y in zip(a, b, strict=True)),
                "mean_abs_error": mean(abs(x - y) for x, y in zip(a, b, strict=True)),
            }
        )
    write(root / "summary.csv", summary)
    write(root / "seeds.csv", per)
    write(root / "prediction.csv", diag)
    print(len(rows), "matched updates;", len(diag), "diagnostics")
    for r in summary:
        if r["step"] == s.STEPS[-1]:
            print(
                r["case"],
                *[
                    round(r[k] * 1e6, 1)
                    for k in ("actual", "lo", "hi", "linear", "draw_sd")
                ],
                r["lower"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=study.Path, default=study.DEST)
    report(p.parse_args().root)
