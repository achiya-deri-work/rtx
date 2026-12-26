"""Rebuild paired latency and learning summaries for direct E32 adjoints."""

import argparse
import json
from pathlib import Path
from statistics import harmonic_mean, mean
from unittest.mock import patch

from .compare_situ_backward import ORDERS
from .compare_situ_mx import speed
from .compare_situ_one_pass import config
from .report_situ_one_pass import save
from .score_nvfp4_goal import quantile


def timings(root):
    rows = []
    for gpu in range(2):
        runs = json.loads((root / f"dspair{gpu}.json").read_text())
        for idx, r in zip(((5, 0) if gpu else (0, 5)), runs, strict=True):
            shape, _, _, reference = config(idx)
            if (
                r["shape"] != list(shape)
                or r["base"] != reference["nv"]
                or r["mx"] != reference["mx"]
                or r["reverse"] != bool(gpu)
                or r["confirm"] != "third"
            ):
                raise ValueError("Incorrect shape, schedule or trial")
            for control in ("mixed_stream", "mx"):
                p = r["pairs"][control]
                for g, order in zip(p["groups"], ORDERS, strict=True):
                    if [v[0] for v in g] != [
                        "mx" if a == "A" else "nv" for a in order
                    ] or p["replays_per_sample"] != 12:
                        raise ValueError("Bad measurements")
                ratios, gain = speed(p["groups"])
                if ratios != p["ratios"] or gain != p["speedup"]:
                    raise ValueError("Unexpected speedup")
                for j, phase in enumerate(("forward", "backward", "joint")):
                    low = min(v[j] for v in ratios)
                    row = {
                        "gpu": gpu,
                        "tokens": 8 * shape[1],
                        "control": control,
                        "phase": phase,
                        "speedup": gain[j],
                        "min_group": low,
                    }
                    for name, tag in (("control", "mx"), ("third", "nv")):
                        t = [
                            1000 * v[j + 1]
                            for g in p["groups"]
                            for v in g
                            if v[0] == tag
                        ]
                        if len(t) != 16 or not all(0 < x < 1e5 for x in t):
                            raise ValueError("Invalid timing")
                        for q in (50, 95, 99):
                            row[f"{name}_p{q}_us"] = quantile(t, q / 100)
                    rows.append(row)
                print(
                    gpu,
                    8 * shape[1],
                    control,
                    *(round(x, 4) for x in gain),
                    round(low, 4),
                )
    save(root / "timings.csv", rows)


def training(root):
    from . import train_situ_down_save as study

    rows = []
    for opt in ("adamw", "muon"):
        with (
            patch.dict(study.MODELS, {study.NAME: study.SPEC}),
            patch.dict(study.COUNTS, {study.NAME: study.SIZES}),
        ):
            study.run(
                argparse.Namespace(
                    root=root / "train", opt=opt, report=True, seeds=study.SEEDS
                )
            )
        for arm in ("fused", *study.ARMS):
            path = study.CONTROL if arm == "fused" else root / "train" / arm
            samples = []
            for seed in study.SEEDS:
                r = json.loads(
                    (path / study.NAME / opt / f"mx-{seed}.json").read_text()
                )
                t = r["records"]
                last = t[-1]
                row = {
                    "optimizer": opt,
                    "arm": arm,
                    "seed": seed,
                    "loss": last["native"]["loss"],
                    "accuracy_pct": 100 * last["native"]["accuracy"],
                    "bf16_loss": last["common"]["loss"],
                    "peak_gib": max(v["peak_allocated"] for v in t[1:]) / 2**30,
                    "k_per_s": harmonic_mean(v["tokens_per_second"] for v in t[2:])
                    / 1000,
                    "max_grad_norm": max(v["grad_norm_max"] for v in t[1:]),
                }
                rows.append(row)
                samples.append(row)
            print(
                opt,
                arm,
                *(round(mean(v[k] for v in samples), 5) for k in list(row)[3:]),
            )
    save(root / "training.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--training", action="store_true")
    a = p.parse_args()
    timings(a.root)
    if a.training:
        training(a.root)
