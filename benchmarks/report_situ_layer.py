"""Audit a pair of E36 layer replays and the corresponding training logs."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from rtx.experimental_situ_eden import SiTUSchedule
from rtx.experimental_situ_moe import SHARED_SCHEDULE, SiTUExpertSchedule

from .check_situ_layer import verify
from .eden_banks import schedule
from .eden_matrix import SEEDS
from .report_eden_banks import contrast, limits, metrics
from .run_eden_matrix import margins, match


def timing(plans, replay, family):
    routed = family == "routed"
    cls = SiTUExpertSchedule if routed else SiTUSchedule
    trials = [t for t in plans["trials"] if t["family"] == family]
    if len(trials) != 8 or any(t["status"] != "ok" for t in trials):
        raise ValueError("Incomplete search")
    choices = [cls(**t["config"]) for t in trials]
    selected = choices.index(cls(**plans[family]))
    ref = SiTUExpertSchedule(**schedule()) if routed else SHARED_SCHEDULE
    if ref not in choices:
        choices.append(ref)
    base = choices.index(ref)
    rows = replay["rows"]
    if (len(rows), replay["reference"], replay["selected"]) != (
        len(choices),
        base,
        selected,
    ):
        raise ValueError("Mismatched plans")
    times = []
    for row in rows:
        groups = row["groups_ms"]
        if len(groups) != 4 or any(len(g) != 4 for g in groups):
            raise ValueError("Missing group")
        if median(t for g in groups for t in g) != row["ms"] or not row["ms"] > 0:
            raise ValueError("Invalid time")
        times.append([median(g) for g in groups])
    best = min(range(len(rows)), key=lambda i: rows[i]["ms"])
    if best != replay["best"]:
        raise ValueError("Mismatched best")
    return {
        "selected_trial": selected + 1,
        "best_trial": best + 1,
        "groups_fastest": sum(
            a == min(group)
            for a, group in zip(times[selected], zip(*times, strict=True), strict=True)
        ),
        "selected_us": 1000 * rows[selected]["ms"],
        "reference_us": 1000 * rows[base]["ms"],
        "speedup": rows[base]["ms"] / rows[selected]["ms"],
        "max_relative_l2": max(max(r["relative_l2"]) for r in rows),
    }


def report(path, opt):
    plans = json.loads((path / "selection.json").read_text())
    replay = json.loads((path / "replay.json").read_text())
    result = {k: timing(plans, replay[k], k) for k in ("routed", "shared")}
    archive = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/e36" / opt / "mx"
    bounds = margins(
        [json.loads((archive / f"mx-{s}.json").read_text()) for s in SEEDS]
    )
    pairs = [verify(path, opt, s, plans) for s in SEEDS]
    match([r for pair in pairs for r in pair])
    for name, runs in zip(
        ("reference", "selected"), zip(*pairs, strict=True), strict=True
    ):
        samples = [metrics(r) for r in runs]
        result[name] = {
            k: mean(m[k] for m in samples)
            for k in (
                "loss",
                "accuracy_pp",
                "common_loss",
                "rate_ktps",
                "peak_gib",
                "clipped_pct",
            )
        }
    result["pairs"] = [contrast(a, b) for a, b in pairs]
    result["paired_limits"] = limits(result["pairs"], bounds)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {opt: report(args.root / opt, opt) for opt in ("adamw", "muon")},
            indent=2,
            allow_nan=False,
        )
    )
