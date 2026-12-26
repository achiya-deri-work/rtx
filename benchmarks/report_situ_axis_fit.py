"""Rebuild the E32 input distributions, paired layer and model timing tables."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from .compare_situ_backward import ORDERS
from .compare_situ_mx import speed
from .compare_situ_one_pass import config
from .profile_eden_factorial import summary
from .report_situ_one_pass import save
from .situ_axis_fit import BANKS
from .train_situ_axis_tiles import CONTROL
from .train_situ_one_pass import NAME

AXES = ("f", "b", "fb")


def screen(root):
    rows = []
    for gpu in (0, 1):
        d = json.loads((root / f"axfit{gpu}.json").read_text())
        draws = d["draws"]
        if (
            d["shape"] != list(config(5 if gpu else 0)[0])
            or d["reverse"] != bool(gpu)
            or [(r["seed"], r["truncated"]) for r in draws]
            != [(s, k) for s in (731, 732, 733) for k in (True, False)]
        ):
            raise ValueError("Changed shapes or input draws")
        for init in (True, False):
            for bank in BANKS:
                for rounding in ("sr", "rn"):
                    arm = f"{bank}_{rounding}"
                    samples = [r["data"][arm] for r in draws if r["truncated"] == init]
                    if any(
                        len(r["scores"]) != 5
                        or any(not (c > 0.85 and 0 <= e < 0.6) for c, e in r["scores"])
                        for r in samples
                    ):
                        raise ValueError("Changed error bounds")
                    rows.append(
                        {
                            "gpu": gpu,
                            "init": init,
                            "arm": arm,
                            **{k + "_us": median(r[k] for r in samples) for k in AXES},
                            **{
                                k + "_l2": mean(r["scores"][i][1] for r in samples)
                                for i, k in enumerate(
                                    ("out", "x", "gate", "down", "route")
                                )
                            },
                        }
                    )
    return rows


def steps(root):
    rows = []
    for gpu, opt in enumerate(("adamw", "muon")):
        ref = json.loads((CONTROL / NAME / opt / "mx-711.json").read_text())
        for label in ("corrected", "grouped"):
            d = json.loads((root / f"axstep{gpu}{label}.json").read_text())
            if (
                d["recompiles"]
                or d["init"] != ref["init_hash"]
                or d["tokens"] != ref["tokens_hash"]
                or any(
                    d[t] != {"equal": label == "grouped", "rng": label == "grouped"}
                    for t in ("early", "late")
                )
                or d["opt"] != opt
                or d["reverse"] != bool(gpu)
                or d["seed"] != 711
                or d["updates_per_sample"] != 8
                or len(d["samples"]) != 64
            ):
                raise ValueError("Changed step run")
            for mode, kind in enumerate(("direct", "replay")):
                for arm in ("third", label):
                    obs = [(i, t) for name, i, t in d["samples"] if name == arm]
                    if "".join("AB"[i] for i, _ in obs) != "".join(ORDERS):
                        raise ValueError("Comparison order")
                    ts = [t for i, t in obs if i == mode]
                    if (
                        len(ts) != 16
                        or not all(0 < t < math.inf for t in ts)
                        or summary(ts) != d["ms"][arm][kind]
                        or d["ms"][arm]["steps"] != 141
                    ):
                        raise ValueError("Changed step timing")
                    phases = d["phases"][arm][kind]
                    rows.append(
                        {
                            "opt": opt,
                            "pair": label,
                            "mode": kind,
                            "arm": arm,
                            **summary(ts),
                            "f_gpu": phases["gpu"]["forward"],
                            "b_gpu": phases["gpu"]["backward"],
                            "b_host": phases["cpu"].get("backward"),
                            "state_equal": d["late"]["equal"],
                            "rng_equal": d["late"]["rng"],
                        }
                    )
    return rows


def paired(root, bank):
    candidate = bank + "_rn"
    rows = []
    for gpu in (0, 1):
        for idx in (0, 5):
            d = json.loads((root / f"ax{bank}{gpu}_{idx}.json").read_text())
            if (
                d["reverse"] != bool(gpu)
                or d["shape"] != list(config(idx)[0])
                or any(
                    set(draw["data"]) != {"mx", "base_sr", candidate}
                    for draw in d["draws"]
                )
                or [(r["seed"], r["truncated"]) for r in d["draws"]]
                != [(s, k) for s in (731, 732, 733) for k in (True, False)]
            ):
                raise ValueError("Changed comparison")
            for baseline in ("base_sr", "mx"):
                pair = d["pairs"][baseline]
                groups = pair["groups"]
                if (
                    pair["replays_per_sample"] != 12
                    or tuple(
                        "".join({"mx": "A", "nv": "B"}[s[0]] for s in group)
                        for group in groups
                    )
                    != ORDERS
                ):
                    raise ValueError("Changed budget")
                ratios, gain = speed(groups)
                if ratios != pair["ratios"] or gain != pair["gain"]:
                    raise ValueError("Changed ratios")
                for i, axis in enumerate(AXES):
                    for arm, name in (("mx", baseline), ("nv", candidate)):
                        us = [
                            r[i + 1] * 1000
                            for group in groups
                            for r in group
                            if r[0] == arm
                        ]
                        if len(us) != 16 or not all(0 < t < math.inf for t in us):
                            raise ValueError("Invalid timing")
                        rows.append(
                            {
                                "gpu": gpu,
                                "tokens": 8192 if idx == 0 else 4096,
                                "pair": baseline,
                                "candidate": candidate,
                                "arm": name,
                                "phase": axis,
                                **summary(us),
                                "speedup": gain[i],
                                "min_group": min(r[i] for r in ratios),
                            }
                        )
    return rows


def timings(root):
    return paired(root, "tail") + paired(root, "base")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    for fn in (screen, steps, timings):
        save(a.root / (fn.__name__ + ".csv"), fn(a.root))
