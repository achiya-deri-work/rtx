"""Audit the exploratory last-block O backward intervention under identical random draws."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from . import report_tail_precision as audit
from . import tail_directions as directions
from . import tail_final_output as last
from . import tail_margins
from . import tail_precision as study
from . import tail_projection_split as split
from .report_nvfp4_tail import write
from .report_tail_split import group_means


def load(root, seed):
    runs = {k: study.read(root, k, seed) for k in study.ARMS}
    for experiment, keys in (
        (split.experiment, split.SPLIT),
        (directions.experiment, directions.ARMS),
        (last.experiment, [last.ARM]),
    ):
        with experiment():
            runs.update({k: study.read(root, k, seed) for k in keys})
    for r in runs.values():
        study.match(r, runs["pre"])
    if len({runs[a]["rng"] for a in ("pre", "sync_fwd", last.ARM)}) != 1:
        raise ValueError("Rounding stream mismatch")
    return runs


def stats(run, end=3000):
    window = run["records"][end // 100 - 4 : end // 100 + 1]
    if len(window) != 5 or window[-1]["step"] != end:
        raise ValueError("Incomplete diagnostic window")
    if any(len(r["rms_max"]) != 16 for r in window):
        raise ValueError("Expected sixteen blocks")
    z = {**audit.window(run, end)}
    for k in ("clip_rate", "grad_norm", "max_norm"):
        z[k] = mean(v[k] for v in window)
    for i, name in enumerate(("attention", "mlp", "residual")):
        z[name + "_rms"] = mean(r["rms_max"][-1][i][0] for r in window)
        z[name + "_amax"] = mean(r["rms_max"][-1][i][1] for r in window)
    z["earlier_attention_rms"] = mean(
        b[0][0] for r in window for b in r["rms_max"][:-1]
    )
    if not all(map(isfinite, z.values())):
        raise ValueError("Invalid diagnostic")
    return z


def report(root):
    margins = tail_margins.check(root)
    dest = root / "directions" / "last_o"
    dest.mkdir(exist_ok=True, parents=True)
    windows = []
    layers = []
    changes = []
    endpoints = []
    for seed in study.SEEDS:
        runs = load(root, seed)
        for arm, r in runs.items():
            for end in range(500, 3001, 500):
                windows.append({"seed": seed, "arm": arm, "end": end, **stats(r, end)})
            for i in range(16):
                vals = [v["rms_max"][i] for v in r["records"][-5:]]
                layers.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "block": i + 1,
                        **{
                            name: mean(t[j][0] for t in vals)
                            for j, name in enumerate(("attention", "mlp", "residual"))
                        },
                    }
                )
        trial = runs[last.ARM]
        x = stats(trial)
        ref = stats(runs["pre"])
        mx = audit.scores(runs["mx"])
        changes.append({"seed": seed, **{k: v - ref[k] for k, v in x.items()}})
        endpoints.append(
            {
                "seed": seed,
                **{
                    k: v - mx[k]
                    for k, v in audit.scores(trial).items()
                    if k.startswith(("native", "common"))
                },
            }
        )
    means = list(group_means(windows, ["arm", "end"], list(windows[0])[3:]))
    limits = []
    for k in list(changes[0])[1:]:
        v = [row[k] for row in changes]
        limits.append(
            {
                "metric": k,
                "delta": mean(v),
                "sd": stdev(v),
                "lower_count": sum(x < 0 for x in v),
            }
        )
    by_arm = {r["arm"]: r for r in means if r["end"] == 3000}
    effects = []
    for k in ("attention_rms", "residual_rms", "native_loss", "common_loss"):
        data = {a: by_arm[a][k] for a in ("pre", last.ARM, "sync_fwd")}
        # Reference switches all 16 QKV and O backward calls, preserving forward and RNG.
        step = data["pre"] - data[last.ARM]
        gap = data["pre"] - data["sync_fwd"]
        effects.append(
            {
                "metric": k,
                **data,
                "last_only_reduction": step,
                "all_projection_reduction": gap,
                "fraction": step / gap if k == "attention_rms" and gap else None,
            }
        )
    for name, data in (
        ("windows", windows),
        ("means", means),
        ("layers", layers),
        ("changes", changes),
        ("limits", limits),
        ("effects", effects),
        ("endpoints", endpoints),
        ("bounds", [audit.bounds(endpoints, margins)]),
    ):
        write(dest / (name + ".csv"), data)
    for effect in effects:
        print(effect)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    report(p.parse_args().root)
