"""Audit tail ablations and emit seed-level matched contrasts."""

import argparse
import json
from dataclasses import asdict
from math import sqrt
from pathlib import Path
from statistics import mean

from . import tail_bf_pairs as bf
from . import tail_expert_sum as experts
from . import tail_grid as grid
from . import tail_six as six
from .report_nvfp4_tail import write

SEEDS = (711, 712)
POLICIES = grid.job.POLICIES | grid.PAIRS | bf.PAIRS


def fetch(root, d, b, scale, seed, arm):
    ref = grid.reference(d, seed)
    path = grid.path(root, d, b, scale, seed, arm)
    if (
        scale == "46"
        and b == 8
        and (
            arm in ("pre", "mx_vod4", "bf16_vod4") or (d == 8 and arm.endswith("_od4"))
        )
    ):
        r = grid.reference(d, seed, arm)
    else:
        r = json.loads(path.read_text())
        m = r["grid"]
        if (m["grid"], m["projection_and_situ"], m["batch"]) != (
            grid.source(),
            scale,
            b,
        ):
            raise ValueError(path)
        if scale == "6":
            if (
                m["probe"]["source"] != six.source()
                or m["probe"]["checks"]["gate_scale_agreement"] < 0.93
            ):
                raise ValueError(path)
        elif m["probe"] != (bf.source() if arm in bf.PAIRS else None):
            raise ValueError(path)
    for k in (
        "depth",
        "seed",
        "matrices",
        "init",
        "tokens",
        "heldout",
        "board",
        "source",
        "torch",
        "lr",
        "start",
    ):
        if ref[k] != r[k]:
            raise ValueError((path, k))
    if (r["name"], r["policy"], r["steps"], r["warm"]) != (
        arm,
        asdict(POLICIES[arm]),
        8000 // b,
        800 // b,
    ):
        raise ValueError(path)
    if [z["step"] for z in r["records"]] != [i * 800 // b for i in range(11)]:
        raise ValueError(path)
    return r


def window(run, end):
    z = run["records"][end - 2 : end + 1]
    return {
        f"{name}_{metric}": mean(t[name][metric] for t in z)
        for name in ("native", "common")
        for metric in ("loss", "accuracy")
    }


def contrasts(root, include_bf, include_six):
    paired = []
    interactions = []
    for d in (8, 16):
        for b in (8, 16):
            for seed in SEEDS:
                identity = None
                for end in (5, 10):
                    scores = {}
                    common = {
                        "depth": d,
                        "batch": b,
                        "seed": seed,
                        "targets": end * 409600,
                    }
                    for scale in ("46", "6") if include_six else ("46",):
                        arms = ["pre", "mx_vod4"]
                        if b == 8 and scale == "46":
                            arms.extend(grid.PAIRS)
                            if include_bf:
                                arms.extend(["bf16_vod4", *bf.PAIRS])
                        for arm in arms:
                            r = fetch(root, d, b, scale, seed, arm)
                            key = (r["records"][0]["common"], r["rng"])
                            if identity is None:
                                identity = key
                            if key != identity:
                                raise ValueError(
                                    (
                                        "Unmatched RNG or shared readout",
                                        d,
                                        b,
                                        seed,
                                        arm,
                                        scale,
                                    )
                                )
                            v = window(r, end)
                            scores[scale, arm] = v
                            base = scores[scale, "pre"]
                            full = scores.get(
                                (
                                    scale,
                                    "bf16_vod4"
                                    if arm.startswith("bf16")
                                    else "mx_vod4",
                                ),
                                v,
                            )
                            paired.append(
                                {
                                    **common,
                                    "scale": scale,
                                    "arm": arm,
                                    **v,
                                    **{f"delta_{k}": v[k] - base[k] for k in v},
                                    "loss_vs_full": v["native_loss"]
                                    - full["native_loss"]
                                    if arm != "pre"
                                    else None,
                                }
                            )
                    if include_six:
                        for metric in ("native_loss", "native_accuracy", "common_loss"):

                            def effect(scale, scores=scores, metric=metric):
                                return (
                                    scores[scale, "mx_vod4"][metric]
                                    - scores[scale, "pre"][metric]
                                )

                            interactions.append(
                                {
                                    **common,
                                    "metric": metric,
                                    "tail_46": effect("46"),
                                    "tail_6": effect("6"),
                                    "interaction": effect("46") - effect("6"),
                                    "scale_pre": scores["46", "pre"][metric]
                                    - scores["6", "pre"][metric],
                                    "scale_tail": scores["46", "mx_vod4"][metric]
                                    - scores["6", "mx_vod4"][metric],
                                }
                            )
    write(root / "paired.csv", paired)
    if interactions:
        write(root / "interaction.csv", interactions)
    for d in (8, 16):
        for b in (8, 16):
            for arm in dict.fromkeys(r["arm"] for r in paired):
                v = [
                    r
                    for r in paired
                    if (r["depth"], r["batch"], r["arm"], r["scale"], r["targets"])
                    == (d, b, arm, "46", 4096000)
                ]
                if v:
                    print(
                        d,
                        b,
                        arm,
                        *[
                            round(mean(t[k] for t in v), 6)
                            for k in (
                                "native_loss",
                                "delta_native_loss",
                                "delta_common_loss",
                                "delta_native_accuracy",
                            )
                        ],
                    )
            for n in (2048000, 4096000):
                v = [
                    r
                    for r in interactions
                    if (r["depth"], r["batch"], r["targets"], r["metric"])
                    == (d, b, n, "native_loss")
                ]
                if v:
                    print(
                        "interaction",
                        d,
                        b,
                        n,
                        *[
                            round(mean(t[k] for t in v), 6)
                            for k in (
                                "tail_46",
                                "tail_6",
                                "interaction",
                                "scale_pre",
                                "scale_tail",
                            )
                        ],
                        [round(t["interaction"], 6) for t in v],
                    )


def expert_report(root):
    seed_stats = []
    for opt in ("muon", "adamw"):
        for seed in (711, 712, 713):
            result = json.loads((root / "experts" / f"{opt}-{seed}.json").read_text())
            if (result["source"], result["opt"], result["seed"]) != (
                experts.source(),
                opt,
                seed,
            ):
                raise ValueError("Probe mismatch")
            for layer in range(7):
                for k in (1, 2, 3, 4):
                    rows = [
                        r
                        for r in result["rows"]
                        if r["k"] == k and (not layer or r["layer"] == layer)
                    ]
                    if (
                        len(rows) != (16 if layer else 96)
                        or max(r["reconstruction"] for r in rows) >= 1e-5
                    ):
                        raise ValueError("Missing or inexact reconstruction")
                    v = {
                        field: mean(r[field] for r in rows) for field in experts.FIELDS
                    }
                    seed_stats.append(
                        {
                            "opt": opt,
                            "seed": seed,
                            "layer": layer or "all",
                            "k": k,
                            **v,
                            "noise_rms": sqrt(v["mse"]),
                            "signal_rms": sqrt(v["signal"]),
                            "relative_rms": sqrt(v["mse"] / v["signal"]),
                            "noise_ratio": v["mse"] / v["independent"],
                            "signal_ratio": v["signal"] / v["signal_diag"],
                        }
                    )
    write(root / "experts" / "summary.csv", seed_stats)
    for opt in ("muon", "adamw"):
        for k in (1, 2, 3, 4):
            z = [
                r
                for r in seed_stats
                if (r["opt"], r["layer"], r["k"]) == (opt, "all", k)
            ]
            print(
                opt,
                k,
                *[
                    round(mean(r[f] for r in z), 7)
                    for f in (
                        "noise_rms",
                        "signal_rms",
                        "relative_rms",
                        "noise_ratio",
                        "signal_ratio",
                        "weight_energy",
                        "noise_var",
                        "raw_mse",
                    )
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=grid.ROOT)
    p.add_argument("--skip-experts", action="store_true")
    p.add_argument("--skip-bf", action="store_true")
    p.add_argument("--skip-six", action="store_true")
    a = p.parse_args()
    contrasts(a.root, not a.skip_bf, not a.skip_six)
    if not a.skip_experts:
        expert_report(a.root)
