"""Audit all measured arms and rebuild the H128 fixed outer trial tables."""

import argparse
import csv
import json
from pathlib import Path
from statistics import harmonic_mean, mean

from .compare_situ_backward import ORDERS
from .compare_situ_mx import speed
from .score_nvfp4_goal import quantile


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def timings(root):
    seen = {}
    samples = []
    table = []
    for gpu in (0, 1):
        records = json.loads((root / f"oneconfirm{gpu}.json").read_text())
        keys = set()
        for r in records:
            e, c, k, d, h = r["shape"]
            key = (e, c)
            if (
                key in keys
                or h != 128
                or r["confirm"] != "mixed_stream"
                or r["reverse"] != bool(gpu)
            ):
                raise ValueError("Wrong study or duplicate")
            keys.add(key)
            if seen.setdefault(key, (r["shape"], r["mx"], r["nv"])) != (
                r["shape"],
                r["mx"],
                r["nv"],
            ):
                raise ValueError("Schedule drift")
            for name in ("mx", "nv"):
                pair = r["pairs"][name]
                if pair["replays_per_sample"] != 12:
                    raise ValueError("Replay count")
                for order, g in zip(ORDERS, pair["groups"], strict=True):
                    if [v[0] for v in g] != [
                        "mx" if tag == "A" else "nv" for tag in order
                    ]:
                        raise ValueError("Incorrect timing order")
                ratios, gain = speed(pair["groups"])
                if ratios != pair["ratios"] or gain != pair["speedup"]:
                    raise ValueError("Inconsistent ratios")
                for i, phase in enumerate(("forward", "backward", "joint")):
                    sample = {
                        "gpu": gpu,
                        "experts": e,
                        "capacity": c,
                        "tokens": e * c // k,
                        "width": d,
                        "k": k,
                        "control": name,
                        "direction": phase,
                        "gain": gain[i],
                        "min_group": min(v[i] for v in ratios),
                        "n": 16,
                    }
                    for label, arm in (("control", "mx"), ("candidate", "nv")):
                        t = [
                            v[i + 1] * 1000
                            for g in pair["groups"]
                            for v in g
                            if v[0] == arm
                        ]
                        if len(t) != 16 or not all(x > 0 for x in t):
                            raise ValueError("Incomplete timing")
                        for p in (50, 95, 99):
                            sample[f"{label}_p{p}_us"] = quantile(t, p / 100)
                    samples.append(sample)
            f, b, j = r["pairs"]["mx"]["speedup"]
            a, _, s = r["pairs"]["nv"]["speedup"]
            low = min(x[0] for x in r["pairs"]["mx"]["ratios"])
            table.append(
                (
                    e,
                    c,
                    gpu,
                    f"| {e} / {e * c // k:,} | {gpu} | {a:.3f} | {s:.3f} | {f:.3f} | {low:.3f} | {b:.3f} | {j:.3f} |",
                )
            )
        if keys != {(32, 512), (32, 1024), (64, 512), (128, 256)}:
            raise ValueError("Missing shape")
    save(root / "timings.csv", samples)
    for *_, s in sorted(table):
        print(s)


def training(root):
    from contextlib import redirect_stdout
    from io import StringIO
    from unittest.mock import patch

    from . import train_situ_one_pass as study

    rows = []
    for opt in ("adamw", "muon"):
        with (
            patch.dict(study.MODELS, {study.NAME: study.SPEC}),
            patch.dict(study.COUNTS, {study.NAME: study.SIZES}),
            redirect_stdout(StringIO()),
        ):
            study.run(
                argparse.Namespace(
                    root=root / "train",
                    opt=opt,
                    steps=600,
                    seeds=study.SEEDS,
                    report=True,
                )
            )
        for mode in study.MODES:
            group = []
            for seed in study.SEEDS:
                run = json.loads(
                    (
                        root / "train" / mode / study.NAME / opt / f"mx-{seed}.json"
                    ).read_text()
                )
                t = run["records"]
                for v in t:
                    if v["expert_x"]["above4"] or any(
                        q["above4"] or q["below6"] for q in v["bank_ranges"].values()
                    ):
                        raise ValueError("Check clipping or underflow")
                tail = t[-1]
                row = {
                    "opt": opt,
                    "arm": mode,
                    "seed": seed,
                    "loss": tail["native"]["loss"],
                    "accuracy_pct": tail["native"]["accuracy"] * 100,
                    "bf16_loss": tail["common"]["loss"],
                    "k_per_sec": harmonic_mean(v["tokens_per_second"] for v in t[2:])
                    / 1000,
                    "peak_gib": max(v["peak_allocated"] for v in t[1:]) / 2**30,
                    "x_max": max(v["expert_x"]["amax"] for v in t),
                    "w_max": max(
                        q["max"] for v in t for q in v["bank_ranges"].values()
                    ),
                }
                group.append(row)
                rows.append(row)
            print(
                "|",
                opt,
                "|",
                mode,
                "|",
                *(
                    f"{mean(r[k] for r in group):.{places}f} |"
                    for k, places in (
                        ("loss", 5),
                        ("accuracy_pct", 3),
                        ("bf16_loss", 5),
                        ("k_per_sec", 1),
                        ("peak_gib", 3),
                    )
                ),
            )
    save(root / "training.csv", rows)
    print("Peaks", max(r["x_max"] for r in rows), max(r["w_max"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--training", action="store_true")
    a = p.parse_args()
    timings(a.root)
    if a.training:
        training(a.root)
