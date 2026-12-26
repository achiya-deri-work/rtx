"""Audit the forward intervention study and compute paired quality, without speed ranking."""

import argparse
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from . import muon_activation_correction as activation
from . import train_muon_forward as job
from .report_eden_duration import quality
from .report_eden_matrix import write


def endpoint(run):
    metrics = [quality(r) for r in run["records"]]
    return {
        **metrics[-1],
        **{"late_" + k: mean(m[k] for m in metrics[-5:]) for k in metrics[-1]},
        "clipped_pct": 100
        * sum(r["clipped"] for r in run["records"][1:])
        / run["steps"],
        "grad_max": max(r["grad_norm_max"] for r in run["records"][1:]),
        "loss600": metrics[6]["loss"],
    }


def contrasts(rows, comparator, limits):
    if len(rows) != 4 or set(rows) != set(comparator):
        raise ValueError("Expected four matched pairs")

    def delta(k):
        return [rows[s][k] - comparator[s][k] for s in sorted(rows)]

    losses = delta("loss")
    accuracy = delta("accuracy_pp")
    t = 2.353363 / sqrt(len(rows))
    upper = mean(losses) + t * stdev(losses)
    lower = mean(accuracy) - t * stdev(accuracy)
    return {
        "loss_delta": mean(losses),
        "loss_sd": stdev(losses),
        "loss_upper": upper,
        "loss_wins": sum(v < 0 for v in losses),
        "accuracy_delta_pp": mean(accuracy),
        "accuracy_lower_pp": lower,
        "accuracy_wins": sum(v > 0 for v in accuracy),
        "late_delta": mean(delta("late_loss")),
        "late_wins": sum(v < 0 for v in delta("late_loss")),
        "common_delta": mean(delta("common_loss")),
        "common_wins": sum(v < 0 for v in delta("common_loss")),
        "late_common_delta": mean(delta("late_common_loss")),
        "clears_screen": upper < limits["loss"] and lower > -100 * limits["accuracy"],
    }


def plot(root, rows):
    """Show paired seeds so an average cannot hide a large reversal."""
    arms = (
        ("mean", "16-channel mean"),
        ("gain", "Row norm"),
        ("weight", "Weight error"),
        ("activation", "Activation error"),
        ("both", "Both errors"),
        ("mx", "MXFP8 reference"),
    )
    seeds = job.study.SEEDS
    lookup = {(r["arm"], r["seed"]): r for r in rows}

    def diff(arm, seed, key):
        return 1e3 * (lookup[arm, seed][key] - lookup["base", seed][key])

    cols = (
        ("loss", "Final native"),
        ("late_loss", "Late native"),
        ("late_common_loss", "Late BF16"),
    )
    bound = max(abs(diff(arm, s, k)) for k, _ in cols for arm, _ in arms for s in seeds)
    radius = 4 * ((int(bound) // 4) + 1)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 431" role="img" aria-label="Held-out loss change relative to uncorrected NVFP4, by seed and correction">',
        '<rect width="1060" height="431" fill="#fcfcfa"/>',
        '<g font-family="system-ui, sans-serif" fill="#1a303e" font-size="14">',
    ]

    def text(x, y, label, size=14, bold=400, anchor="middle"):
        svg.append(
            f'<text x="{x}" y="{y}" font-weight="{bold}" font-size="{size}" text-anchor="{anchor}">{label}</text>'
        )

    text(21, 32, "Muon validation loss change vs uncorrected NVFP4", 22, 650, "start")
    text(
        21,
        57,
        "Loss × 1,000   ·   Left of zero favors the intervention   ·   Late averages steps 2,600–3,000",
        15,
        400,
        "start",
    )
    for i, (_, label) in enumerate(arms):
        y = 132 + 43 * i
        if i % 2 == 0:
            svg.append(
                f'<rect x="8" y="{y - 21}" width="1044" height="42" fill="#edf2f6"/>'
            )
        text(20, y + 5, label, 15, 550, "start")
    for j, (k, label) in enumerate(cols):
        x = 315 + 291 * j
        text(x, 91, label, 16, 600)
        for tick in (-radius, 0, radius):
            xx = x + 118 * tick / radius
            color = "#8797a0" if not tick else "#d7dfe4"
            svg.append(f'<path d="M{xx} 105V367" stroke="{color}"/>')
            text(xx, 384, f"{tick:g}", 13)
        for i, (arm, _) in enumerate(arms):
            y = 132 + 43 * i
            vals = [diff(arm, s, k) for s in seeds]
            for idx, v in enumerate(vals):
                svg.append(
                    f'<circle cx="{x + 118 * v / radius:.1f}" cy="{y - 12 + 8 * idx}" r="3.6" fill="#678aa2"><title>{seeds[idx]} · {v:+.3f}</title></circle>'
                )
            xx = x + 118 * mean(vals) / radius
            svg.append(
                f'<path d="M{xx:.1f} {y - 7}l6 7 -6 7 -6 -7Z" fill="#b64718" stroke="white"><title>Mean {mean(vals):+.3f}</title></path>'
            )
    text(
        21,
        415,
        "Blue dots show seeds 711–714 from top to bottom. Orange diamonds show the mean.",
        14,
        400,
        "start",
    )
    (root / "paired.svg").write_text("\n".join([*svg, "</g></svg>"]))


def report(root):
    _, limits = job.study.controls(job.HISTORY)
    with (job.BASE / "updates/endpoints.csv").open() as f:
        frozen = {
            (int(r["seed"]), r["projection"]): r["state_hash"]
            for r in csv.DictReader(f)
            if r["ns"] == "5"
        }
    arms = ("mx", "base", *job.correction.MODES, "activation")
    values = {arm: {} for arm in arms}
    endpoints = []
    trajectory = []
    boards = {}
    for seed in job.study.SEEDS:
        runs = {
            arm: job.control(root, arm, seed)
            if arm in ("mx", "base")
            else activation.run(root, seed, True)
            if arm == "activation"
            else job.train(root, arm, seed, True)
            for arm in arms
        }
        job.study.match(list(runs.values()))
        if any(
            runs[arm]["state_hash"] != frozen[seed, key]
            for arm, key in (("mx", "mx"), ("base", "nv"))
        ):
            raise ValueError("Control state differs from archived five-iteration study")
        for arm, r in runs.items():
            if r["board_hash"] != boards.setdefault(seed % 2, r["board_hash"]):
                raise ValueError("Device changed within seed group")
            key = {"arm": arm, "seed": seed}
            values[arm][seed] = endpoint(r)
            endpoints.append(
                {**key, **values[arm][seed], "state_hash": r["state_hash"]}
            )
            for item in r["records"]:
                trajectory.append({**key, "step": item["step"], **quality(item)})
    if len(set(boards.values())) != 2:
        raise ValueError("Expected two HOME boards")
    plot(root, endpoints)
    averages = []
    paired = []
    for arm, rows in values.items():
        averages.append(
            {
                "arm": arm,
                **{
                    k: mean(r[k] for r in rows.values())
                    for k in next(iter(rows.values()))
                },
            }
        )
        for ref in ("base", "mx"):
            if arm != ref:
                paired.append(
                    {"arm": arm, "control": ref, **contrasts(rows, values[ref], limits)}
                )
    interactions = []
    for seed in job.study.SEEDS:
        row = {"seed": seed}
        for k in (
            "loss",
            "accuracy_pp",
            "late_loss",
            "common_loss",
            "late_common_loss",
        ):
            base, x, w, both = [
                values[arm][seed][k] for arm in ("base", "activation", "weight", "both")
            ]
            row[k + "_activation"] = ((x - base) + (both - w)) * 0.5
            row[k + "_weight"] = ((w - base) + (both - x)) * 0.5
            row[k + "_interaction"] = both - x - w + base
        interactions.append(row)
    for name, table in (
        ("factorial", interactions),
        ("endpoints", endpoints),
        ("summary", averages),
        ("paired", paired),
        ("trajectory", trajectory),
    ):
        write(root, name, table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=job.ROOT)
    with job.saved.recipe():
        report(p.parse_args().root)
