"""Audit mixed projection precision against archived four-seed controls."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from . import muon_mixed_forward as mixed
from . import muon_selective_correction as select
from . import profile_muon_mixed as profile
from .muon_mixed_forward import job
from .report_eden_duration import quality
from .report_eden_matrix import interpolate, write
from .report_muon_forward import contrasts, endpoint


def collect(root):
    with (root / "selective" / "endpoints.csv").open() as f:
        hashes = {
            (r["arm"], int(r["seed"])): r["state_hash"] for r in csv.DictReader(f)
        }
    result = {}
    for seed in job.study.SEEDS:
        trials = {k: job.control(root, k, seed) for k in ("base", "mx")}
        trials["vo"] = select.run(root, "vo", seed, True)
        for k, r in trials.items():
            if hashes[k, seed] != r["state_hash"]:
                raise ValueError("Changed reference")
        trials.update({m: mixed.run(root, m, seed, True) for m in mixed.MODES})
        job.study.match(list(trials.values()))
        for m, r in trials.items():
            if (
                r["board_hash"] != trials["base"]["board_hash"]
                or r["optim_recipe"] != trials["base"]["optim_recipe"]
                or r["records"][0]["common"] != trials["base"]["records"][0]["common"]
            ):
                raise ValueError("Changed initial readout, board or optimizer")
            if r["state_hash"] in {v["state_hash"] for v in result.values()}:
                raise ValueError("Duplicate state")
            result[m, seed] = r
    return result


def analyze(root, records):
    dst = root / "mixed"
    dst.mkdir(exist_ok=True)
    _, limits = job.study.controls(job.HISTORY)
    scores = {}
    points = []
    trace = []
    for (arm, seed), r in records.items():
        row = endpoint(r)
        scores.setdefault(arm, {})[seed] = row
        points.append(
            {
                "arm": arm,
                "seed": seed,
                **row,
                "state_hash": r["state_hash"],
                "steady_peak_bytes": max(p["peak_allocated"] for p in r["records"][2:]),
            }
        )
        trace.extend(
            {"arm": arm, "seed": seed, "step": p["step"], **quality(p)}
            for p in r["records"]
        )
    means = []
    paired = []
    for arm, rows in scores.items():
        means.append(
            {
                "arm": arm,
                **{
                    k: mean(r[k] for r in rows.values())
                    for k in next(iter(rows.values()))
                },
            }
        )
        for ref in ("base", "mx", "vo", "mix_all"):
            if arm == ref:
                continue
            stats = contrasts(rows, scores[ref], limits)
            if ref != "mx":
                stats["clears_screen"] = ""
            paired.append({"arm": arm, "control": ref, **stats})
    effects = []
    for metric in (
        "loss",
        "late_loss",
        "common_loss",
        "late_common_loss",
        "accuracy_pp",
    ):
        vals = {
            str(s): scores["mix_vo"][s][metric]
            - scores["mix_v"][s][metric]
            - scores["mix_o"][s][metric]
            + scores["base"][s][metric]
            for s in job.study.SEEDS
        }
        effects.append({"metric": metric, "mean": mean(vals.values()), **vals})
    for name, rows in (
        ("summary", means),
        ("trajectory", trace),
        ("endpoints", points),
        ("paired", paired),
        ("interaction", effects),
    ):
        write(dst, name, rows)


def plot(dst, records, times):
    labels = {
        "mix_o": "O",
        "mix_v": "V",
        "mix_vo": "V + O",
        "mix_all": "All, NVFP4 backward",
        "mx": "All, MXFP8 backward",
    }
    traces = {key: endpoint(r) for key, r in records.items()}

    def losses(arm, metric):
        return [
            1000 * (traces[arm, s][metric] - traces["base", s][metric])
            for s in job.study.SEEDS
        ]

    def costs(arm):
        return [
            100 * (t["relative_ms"] - 1)
            for t in times
            if t["arm"] == arm and t["kind"] == "step"
        ]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 976 341" role="img" aria-label="Paired loss and training step changes with MXFP8 forward projections relative to NVFP4">',
        '<rect width="976" height="341" fill="#f7f9fa"/>',
        '<g font-family="system-ui,sans-serif" font-size="14" fill="#173146">',
    ]

    def text(x, y, label, weight=400, anchor="start", size=14):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{label}</text>'
        )

    text(18, 29, "Change from NVFP4 projections", 650, size=20)
    text(
        18,
        53,
        "Dots show individual seeds or GPUs. A dark tick marks the mean. Lower is better in all three panels.",
    )
    text(18, 90, "MXFP8 forward", 650)
    for i, (arm, label) in enumerate(labels.items()):
        y = 120 + i * 42
        if i % 2 == 0:
            svg.append(
                f'<rect x="10" y="{y - 19}" width="956" height="38" fill="#e9eff3"/>'
            )
        text(18, y + 5, label)
    for j, (title, series) in enumerate(
        (
            ("Final loss × 1,000", {a: losses(a, "loss") for a in labels}),
            ("Late loss × 1,000", {a: losses(a, "late_loss") for a in labels}),
            ("Update time (%)", {a: costs(a) for a in labels}),
        )
    ):
        x = 336 + 246 * j
        bound = int(max(abs(v) for vs in series.values() for v in vs)) + 1
        text(x, 90, title, 650, "middle")
        for delta in (-1, 0, 1):
            z = x + 100 * delta
            color = "#a5b3bf" if delta == 0 else "#d7e1e7"
            svg.append(f'<path d="M{z} 100 V307" stroke="{color}"/>')
            text(z, 328, str(delta * bound), 400, "middle")
        for i, vals in enumerate(series.values()):
            y = 120 + i * 42
            z = x + 100 * mean(vals) / bound
            svg.append(
                f'<path d="M{z} {y - 15}v30" stroke="#173146" stroke-width="3"/>'
            )
            for n, v in enumerate(vals):
                z = x + 100 * v / bound
                color = "#007b75" if v < 0 else "#c36521"
                h = y + (n - (len(vals) - 1) / 2) * 8
                svg.append(
                    f'<circle cx="{z}" cy="{h}" r="3.8" fill="{color}"><title>{v:+.3f}</title></circle>'
                )
    (dst / "paired.svg").write_text("\n".join(svg + ["</g></svg>"]))


def timing(dst, records):
    times = []
    budget = []
    for g in range(2):
        seed = g + 711
        for kind in ("projection", "step"):
            doc = json.loads((dst / f"{kind}{g}.json").read_text())
            if (
                doc["source"] != profile.fingerprint()
                or doc["seed"] != seed
                or doc["board"] != records["base", seed]["board_hash"]
                or doc["reverse"] != bool(g)
            ):
                raise ValueError("Timing mismatch")
            for arm in profile.CASES:
                stats = doc["stats"][arm]
                for gi, order in enumerate(profile.ORDERS):
                    samples = [
                        r
                        for r in doc["samples"]
                        if r["pair"] == arm and r["group"] == gi
                    ]
                    if [r["arm"] for r in samples] != [
                        arm if (x == "B") ^ bool(g) else "base" for x in order
                    ]:
                        raise ValueError("Wrong order")
                    candidate, base = [
                        median(r["ms"] for r in samples if r["arm"] == name)
                        for name in (arm, "base")
                    ]
                    if candidate / base != stats["groups"][gi]:
                        raise ValueError("Changed timing")
                row = {
                    "gpu": g,
                    "kind": kind,
                    "arm": arm,
                    "relative_ms": median(stats["groups"]),
                    "pooled_relative_ms": stats["candidate"]["p50"]
                    / stats["base"]["p50"],
                    **{
                        label + "_" + q: v
                        for label in ("base", "candidate")
                        for q, v in stats[label].items()
                    },
                }
                for k in ("forward", "backward", "adamw"):
                    for name in ("base", arm):
                        row[("base" if name == "base" else "candidate") + "_" + k] = (
                            doc["phases"][arm][name]["gpu"][k] if kind == "step" else ""
                        )
                times.append(row)
        costs = {k: v["cost"] for k, v in doc["stats"].items()}
        costs["base"] = 1.0
        horizon = 3000 * min(costs.values())
        for s in job.study.SEEDS[g::2]:
            for arm, cost in costs.items():
                curve = [
                    (p["step"] * cost, p["step"], *quality(p).values())
                    for p in records[arm, s]["records"]
                ]
                steps, loss, acc, common, cacc = interpolate(curve, horizon)
                # Sensitivity to the large last-interval loss swing.
                window = [
                    interpolate(curve, horizon * t / 3000)
                    for t in range(2600, 3001, 100)
                ]
                budget.append(
                    {
                        "gpu": g,
                        "seed": s,
                        "arm": arm,
                        "nv_steps_budget": horizon,
                        "steps": steps,
                        "loss": loss,
                        "accuracy_pp": acc,
                        "common_loss": common,
                        "common_accuracy_pp": cacc,
                        "late_loss": mean(point[1] for point in window),
                        "late_accuracy_pp": mean(point[2] for point in window),
                        "late_common_loss": mean(point[3] for point in window),
                    }
                )
    plot(dst, records, times)
    write(dst, "timing", times)
    write(dst, "equal_time_estimates", budget)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=job.ROOT)
    p.add_argument("--quality-only", action="store_true")
    args = p.parse_args()
    with job.saved.recipe():
        records = collect(args.root)
        analyze(args.root, records)
        if not args.quality_only:
            timing(args.root / "mixed", records)
