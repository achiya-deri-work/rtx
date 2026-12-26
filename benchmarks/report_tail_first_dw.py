"""Audit the first-block QKV dW comparison and summarize paired training windows."""

import argparse
import json
from math import isfinite
from pathlib import Path

from . import report_tail_precision as audit
from . import tail_first_dw as f
from .report_nvfp4_tail import write
from .report_tail_head_muon import aggregate_effects
from .report_tail_split import group_means

study = f.study


def load(root, seed):
    ref = f.policy.control(root, "pre", seed)
    mx = f.policy.control(root, "mx", seed)
    study.match(mx, ref)
    runs = {"all_mx": mx, "nv": ref}
    for mode in f.MODES:
        r = json.loads(f.path(root, mode, seed).read_text())
        f.validate(r, ref, mode)
        runs[mode] = r
    if len({v["final"] for v in runs.values()}) != 4:
        raise ValueError("Duplicate endpoint")
    for v in runs.values():
        for t in v["records"][1:]:
            if not (0 < t["grad_norm"] <= t["max_norm"] and 0 <= t["clip_rate"] <= 1):
                raise ValueError("Invalid gradients")
            if not all(
                isfinite(t[k][m])
                for k in ("native", "common")
                for m in ("loss", "accuracy")
            ):
                raise ValueError("Invalid score")
    return runs


def contrasts(v):
    return {
        "bf16_minus_nv": v["bf16"] - v["nv"],
        "mx_minus_nv": v["mx"] - v["nv"],
        "bf16_minus_mx": v["bf16"] - v["mx"],
        **{k + "_gap": v[k] - v["all_mx"] for k in ("nv", "mx", "bf16")},
    }


def report(root):
    dest = root / f.DEST
    margins = f.h.tail_margins.check(root)
    seeds = []
    windows = []
    effects = []
    for seed in study.SEEDS:
        runs = load(root, seed)
        for name, r in runs.items():
            scores = audit.scores(r)
            for k in ("steady_tps", "wall_s"):
                del scores[k]
            seeds.append({"seed": seed, "arm": name, **scores})
        for step in range(500, 3001, 100):
            w = {name: audit.window(r, step) for name, r in runs.items()}
            for name, vals in w.items():
                windows.append({"seed": seed, "arm": name, "step": step, **vals})
            for metric in w["nv"]:
                values = {name: r[metric] for name, r in w.items()}
                effects.append(
                    {"seed": seed, "step": step, "metric": metric, **contrasts(values)}
                )
    summary = list(group_means(seeds, ["arm"], list(seeds[0])[2:]))
    checks = []
    for name in ("nv", *f.MODES):
        deltas = []
        for seed in study.SEEDS:
            scores = {row["arm"]: row for row in seeds if row["seed"] == seed}
            deltas.append(
                {
                    key: scores[name][key] - scores["all_mx"][key]
                    for key in ("native_loss", "native_accuracy")
                }
            )
        checks.append({"arm": name, **audit.bounds(deltas, margins)})
    for name, rows in (
        ("seeds", seeds),
        ("summary", summary),
        ("bounds", checks),
        ("windows", windows),
        ("effects", effects),
        ("means", list(aggregate_effects(effects))),
    ):
        write(dest / (name + ".csv"), rows)
    for r in summary:
        print(
            r["arm"],
            r["late_native_loss"],
            r["late_native_accuracy"],
            r["late_common_loss"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    report(parser.parse_args().root)
