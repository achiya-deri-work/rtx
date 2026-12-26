"""Audit the matched byte LM matrix and report completed seed triplets."""

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path
from statistics import mean, stdev

from .eden_matrix import ARMS, MODELS, OPTIMIZERS, SEEDS, STEPS, recipe_id
from .report_eden_training import compare
from .run_eden_matrix import checked, margins, match, record_path


def curve(r):
    """Cumulative measured training seconds after warmup with native quality."""
    t = 0.0
    rows = []
    for point in r["records"][1:]:
        if point["step"] > 100:
            t += 100 * r["batch"] * r["seq"] / point["tokens_per_second"]
        rows.append(
            (
                t,
                point["step"],
                point["native"]["loss"],
                point["native"]["accuracy"] * 100,
            )
        )
    return rows


def interpolate(rows, t):
    for start, end in itertools.pairwise(rows):
        if start[0] <= t <= end[0]:
            f = (t - start[0]) / (end[0] - start[0])
            return [x + (y - x) * f for x, y in zip(start[1:], end[1:], strict=True)]
    raise ValueError("Outside measured training window")


def paired(name, opt, controls):
    bf, mx, nv = (controls[k] for k in ARMS)
    stats = compare(mx, nv)
    compare(bf, nv)
    a, b = curve(mx), curve(nv)
    horizon = min(a[-1][0], b[-1][0])
    mstep, mloss, macc = interpolate(a, horizon)
    nstep, nloss, nacc = interpolate(b, horizon)
    row = {
        "model": name,
        "optimizer": opt,
        **stats,
        "seconds_after_warmup": horizon,
        "mx_time_step": mstep,
        "nv_time_step": nstep,
        "loss_gap_at_equal_time": nloss - mloss,
        "accuracy_gap_at_equal_time_pp": nacc - macc,
        "speedup": a[-1][0] / b[-1][0],
    }
    for arm, r in controls.items():
        end = r["records"][-1]
        row.update(
            {
                f"{arm}_loss": end["native"]["loss"],
                f"{arm}_accuracy_pct": end["native"]["accuracy"] * 100,
                f"{arm}_clipped_pct": 100
                * sum(t["clipped"] for t in r["records"][1:])
                / STEPS,
                f"{arm}_max_grad": max(t["grad_norm_max"] for t in r["records"][1:]),
                f"{arm}_peak_gib": max(t["peak_allocated"] for t in r["records"][2:])
                / 2**30,
                f"{arm}_steady_ktps": (STEPS - 100)
                * r["batch"]
                * r["seq"]
                / curve(r)[-1][0]
                / 1000,
            }
        )
    return row


def summarize(root, name, opt, rows, mx):
    out = {"model": name, "optimizer": opt, "seeds": len(rows)}
    for key in rows[0]:
        if key not in ("model", "optimizer", "seed"):
            out[key] = mean(r[key] for r in rows)
    for key, sign in (("loss_gap", 1), ("accuracy_gap_pp", -1)):
        out[key + "_limit"] = out[key] + sign * 2.919986 * stdev(
            r[key] for r in rows
        ) / math.sqrt(len(rows))
    if name in ("dense32", "moe82"):
        out.update(loss_margin=None, accuracy_margin_pp=None, resolution="discovery")
    else:
        doc = json.loads((root / name / opt / "margins.json").read_text())
        if doc != margins(mx):
            raise ValueError("Incorrect control registration")
        passed = (
            out["loss_gap_limit"] < doc["loss"]
            and out["accuracy_gap_pp_limit"] > -doc["accuracy_pp"]
        )
        out.update(
            loss_margin=doc["loss"],
            accuracy_margin_pp=doc["accuracy_pp"],
            resolution="within" if passed else "not established",
        )
    return out


def write(root, name, rows):
    p = root / (name + ".csv")
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(p)


def report(root):
    identity = recipe_id()
    info = []
    pairs = []
    summary = []
    for name in MODELS:
        model_rows = []
        for opt in OPTIMIZERS:
            complete = {}
            for seed in SEEDS:
                runs = {}
                for arm in ARMS:
                    p = record_path(root, name, opt, arm, seed)
                    step = None
                    if p.exists():
                        r = json.loads(p.read_text())
                        step = r["records"][-1]["step"]
                        if step == STEPS:
                            runs[arm] = checked(r, name, opt, arm, seed, identity)
                    info.append(
                        {
                            "model": name,
                            "optimizer": opt,
                            "seed": seed,
                            "arm": arm,
                            "step": step,
                            "file": str(p.relative_to(root.parent)),
                        }
                    )
                model_rows.extend(runs.values())
                if len(runs) == 3:
                    complete[seed] = runs
            match(model_rows)
            matched = [paired(name, opt, runs) for runs in complete.values()]
            pairs.extend(matched)
            if len(matched) == len(SEEDS):
                summary.append(
                    summarize(
                        root, name, opt, matched, [r["mx"] for r in complete.values()]
                    )
                )
    root.mkdir(exist_ok=True, parents=True)
    write(root, "status", info)
    write(root, "pairs", pairs)
    write(root, "summary", summary)
    return (
        sum(row["step"] == STEPS for row in info),
        len(info),
        sum((row["step"] or 0) for row in info),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    last = None
    while True:
        state = report(a.root)
        if state != last:
            print(
                f"{state[0]}/{state[1]} complete, {state[2]} optimizer steps",
                flush=True,
            )
            changed = time.monotonic()
            last = state
        if not a.follow or state[0] == state[1] or time.monotonic() - changed > 1800:
            break
        time.sleep(30)
