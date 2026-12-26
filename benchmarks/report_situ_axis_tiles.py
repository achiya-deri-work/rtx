"""Recompute identical-budget E32 ratios from raw event timings."""

import argparse
import json
from pathlib import Path

from .compare_situ_backward import ORDERS
from .compare_situ_mx import speed
from .compare_situ_one_pass import config
from .report_situ_one_pass import save
from .score_nvfp4_goal import quantile

SCHEDULES = {
    "axconfirm": "x64+pairsx",
    "axrngconfirm": "x64+pairsx+rng",
    "axserial": "x64+pairss+rng",
    "normal0": "x64+pairss+rng",
    "normal1": "x64+pairsx+rng",
    "axzero": "corrected",
    "axsafe": "corrected",
}


def report(root):
    rows = []
    for prefix, tag in SCHEDULES.items():
        ordinary = prefix.startswith("normal") or prefix == "axsafe"
        corrected = tag == "corrected"
        draw = "ordinary" if ordinary else "zeros"
        for gpu in (0, 1):
            runs = json.loads((root / f"{prefix}{gpu}.json").read_text())
            indices = (5, 0) if gpu else (0, 5)
            if corrected:
                indices = (0,) if ordinary else (0, 5)
            for idx, r in zip(indices, runs, strict=True):
                shape, _, _, reference = config(idx)
                if (
                    r["shape"] != list(shape)
                    or r["base"] != reference["nv"]
                    or r["mx"] != reference["mx"]
                    or r["reverse"] != bool(gpu)
                    or (not corrected and r["confirm"] != tag)
                    or (
                        corrected
                        and (
                            set(r["draws"]) != {"726", "875", "876"}
                            or any(
                                set(t) != {"mx", "serial", "third", "safe", "corrected"}
                                for t in r["draws"].values()
                            )
                        )
                    )
                    or (ordinary and r.get("timing_seed") != 726)
                    or (not ordinary and r.get("timing_seed", 876) != 876)
                ):
                    raise ValueError("Wrong E32 study or schedule")
                summary = []
                for control in ("serial" if corrected else "third", "mx"):
                    p = r["pairs"][control]
                    for g, order in zip(p["groups"], ORDERS, strict=True):
                        if [v[0] for v in g] != [
                            "mx" if a == "A" else "nv" for a in order
                        ] or p["replays_per_sample"] != 12:
                            raise ValueError("Missing or reordered samples")
                    ratios, gain = speed(p["groups"])
                    if ratios != p["ratios"] or gain != p["speedup"]:
                        raise ValueError("Invalid ratio")
                    summary.extend(gain)
                    for j, phase in enumerate(("forward", "backward", "joint")):
                        row = {
                            "draw": draw,
                            "schedule": tag,
                            "gpu": gpu,
                            "tokens": shape[1] * 8,
                            "control": control,
                            "phase": phase,
                            "speedup": gain[j],
                            "groups_at_135": sum(v[j] >= 1.35 for v in ratios),
                            "min_group": min(v[j] for v in ratios),
                        }
                        for name, arm in (("control", "mx"), ("test", "nv")):
                            vals = [
                                v[j + 1] * 1000
                                for g in p["groups"]
                                for v in g
                                if v[0] == arm
                            ]
                            if len(vals) != 16 or not all(0 < v < 1e5 for v in vals):
                                raise ValueError("Invalid timing")
                            for q in (50, 95, 99):
                                row[f"{name}_p{q}_us"] = quantile(vals, q / 100)
                        rows.append(row)
                print(
                    "|",
                    draw,
                    "|",
                    tag,
                    "|",
                    gpu,
                    "|",
                    shape[1] * 8,
                    "|",
                    *(f"{v:.3f} |" for v in summary),
                )
    save(root / "timings.csv", rows)
    coverage = []
    for draw in ("ordinary", "zeros"):
        for tokens in (4096, 8192):
            for tag in dict.fromkeys(
                r["schedule"]
                for r in rows
                if r["draw"] == draw and r["tokens"] == tokens
            ):
                group = [
                    r
                    for r in rows
                    if r["draw"] == draw
                    and r["schedule"] == tag
                    and r["tokens"] == tokens
                    and r["control"] == "mx"
                ]
                phases = [r for r in group if r["phase"] != "joint"]
                if len(phases) != 4 or len(group) != 6:
                    raise ValueError("Missing paired measurements")
                entry = {"draw": draw, "tokens": tokens, "schedule": tag}
                for phase in ("forward", "backward", "joint"):
                    values = [r for r in group if r["phase"] == phase]
                    entry[phase + "_low_group"] = min(r["min_group"] for r in values)
                    entry[phase + "_groups_at_135"] = sum(
                        r["groups_at_135"] for r in values
                    )
                entry["pass_both"] = all(r["groups_at_135"] == 4 for r in phases)
                coverage.append(entry)
    save(root / "coverage.csv", coverage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
