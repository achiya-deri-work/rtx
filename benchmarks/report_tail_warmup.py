"""Verify the mixed warmup trajectories and contrast with both pure controls."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from . import report_tail_precision as audit
from . import tail_margins
from . import tail_mx_warmup as run
from . import tail_precision as study
from .report_nvfp4_tail import write


def time_at(step, mx_ms, nv_ms):
    return (min(step, run.WARM) * mx_ms + max(0, step - run.WARM) * nv_ms) / 1000


def equal_budget(end, mx_ms, nv_ms, ref_ms):
    """Stop when either arm reaches end, charging both for their own updates."""
    budget = min(time_at(end, mx_ms, nv_ms), end * ref_ms / 1000)
    elapsed = budget * 1000
    warm_ms = run.WARM * mx_ms
    hybrid = min(elapsed, warm_ms) / mx_ms + max(0, elapsed - warm_ms) / nv_ms
    return budget, min(end, hybrid), min(end, elapsed / ref_ms)


def read(root, seed):
    r = json.loads((root / f"{run.ARM}-{seed}.json").read_text())
    run.check(root, r, seed)
    return r


def report(root):
    margins = tail_margins.check(root)
    out = root / "warmup"
    out.mkdir(exist_ok=True)
    changes = []
    trajectories = []
    switch = []
    summary = []
    comparisons = []
    budgets = []
    for seed in study.SEEDS:
        r = read(root, seed)
        mx = study.read(root, "mx", seed)
        nv = study.read(root, "pre", seed)
        if r["final"] == nv["final"]:
            raise ValueError("Unchanged NV model")
        before = r["records"][3]["native"]
        boundary = r["switch"]
        switch.append(
            {
                "seed": seed,
                "loss_before": before["loss"],
                "loss_after": boundary["native"][0],
                "accuracy_before": before["accuracy"],
                "accuracy_after": boundary["native"][1],
                "state": boundary["state"],
            }
        )
        measure, _ = audit.timing(root, "pre", 713 + (seed - 713) % 2)
        mx_ms = measure["mx_p50"]
        nv_ms = mx_ms / measure["speed"]
        seconds = time_at(3000, mx_ms, nv_ms)
        for arm, trial in (("mx", mx), ("pre", nv), (run.ARM, r)):
            for step in range(500, 3001, 100):
                trajectories.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "step": step,
                        **audit.window(trial, step),
                    }
                )
            scores = audit.scores(trial)
            # First steady interval of the hybrid includes transition checks.
            scores["steady_tps"] = (
                409600 * 26 / sum(t["seconds"] for t in trial["records"][5:])
            )
            scores["modeled_s"] = {"mx": mx_ms * 3, "pre": nv_ms * 3, run.ARM: seconds}[
                arm
            ]
            summary.append({"arm": arm, "seed": seed, **scores})
        for name, base in (("mx", mx), ("pre", nv)):
            ref_ms = mx_ms if name == "mx" else nv_ms
            for end in range(2000, 3001, 100):
                budget, candidate_step, ref_step = equal_budget(
                    end, mx_ms, nv_ms, ref_ms
                )
                candidate = audit.window(r, candidate_step)
                reference = audit.window(base, ref_step)
                budgets.append(
                    {
                        "seed": seed,
                        "against": name,
                        "end": end,
                        "seconds": budget,
                        "hybrid_steps": candidate_step,
                        "reference_steps": ref_step,
                        **{k: v - reference[k] for k, v in candidate.items()},
                    }
                )
            ref = audit.scores(base)
            diff = {
                k: t - ref[k]
                for k, t in audit.scores(r).items()
                if k.startswith(("native_", "late_", "common_"))
            }
            changes.append({"seed": seed, "against": name, **diff})
    for arm in ("mx", "pre"):
        group = [r for r in changes if r["against"] == arm]
        for metric in (
            "native_loss",
            "native_accuracy",
            "late_native_loss",
            "late_native_accuracy",
            "late_common_loss",
            "late_common_accuracy",
        ):
            v = [r[metric] for r in group]
            sign = 1 if metric.endswith("_loss") else -1
            lim = mean(v) + sign * margins["t95_3df"] * stdev(v) / 2
            margin = (
                margins[metric[7:]]
                if arm == "mx" and metric.startswith("native_")
                else None
            )
            comparisons.append(
                {
                    "against": arm,
                    "metric": metric,
                    "mean": mean(v),
                    "sd": stdev(v),
                    "one_sided_limit": lim,
                    "wins": sum(sign * x < 0 for x in v),
                    "margin": margin,
                    "pass": None if margin is None else sign * lim < margin,
                }
            )
    means = [
        {"arm": arm, **audit.aggregate([r for r in summary if r["arm"] == arm])}
        for arm in ("mx", "pre", run.ARM)
    ]
    for name, rows in (
        ("summary", means),
        ("seeds", summary),
        ("differences", changes),
        ("switch", switch),
        ("curves", trajectories),
        ("limits", comparisons),
        ("equal_time", budgets),
    ):
        write(out / (name + ".csv"), rows)
    for m in means:
        print(
            m["arm"],
            m["native_loss"],
            m["late_native_loss"],
            m["late_common_loss"],
            m["modeled_s"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    report(p.parse_args().root)
