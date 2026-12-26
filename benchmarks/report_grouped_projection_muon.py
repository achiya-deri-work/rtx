"""Validate the D512 grouping results and export sustained and paired measurements."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from . import train_grouped_projection_muon as training
from .profile_eden_factorial import BATCH, ORDERS, summary
from .report_eden_matrix import write


def peak(run):
    return max(x["peak_allocated"] for x in run["records"][1:]) / 2**20


def report(root):
    sustained = []
    paired = []
    for gpu, seed in enumerate((711, 712)):
        training.train(root, seed, True, None)
        doc = json.loads((root / f"gpu{gpu}.json").read_text())
        if (
            doc["seed"] != seed
            or doc["reverse"] != bool(gpu)
            or doc["batch"] != BATCH
            or doc["optimizer"]
            != sha256(Path(training.grouped.__file__).read_bytes()).hexdigest()
            or doc["source"] != training.study.source()
        ):
            raise ValueError("Different measurement recipe")
        for mode in ("mx", "base"):
            for label in ("direct", "replay"):
                key = {
                    "gpu": gpu,
                    "seed": seed,
                    "projection": "MXFP8" if mode == "mx" else "NVFP4",
                    "dispatch": label,
                }
                ctrl, test = [
                    json.loads(
                        training.study.path(path / label, mode, seed).read_text()
                    )
                    for path in (training.BASE / "muon_replay", root)
                ]
                old, new = [training.harness.rate(r) / 1e3 for r in (ctrl, test)]
                sustained.append(
                    {
                        **key,
                        "stock_ktps": old,
                        "grouped_ktps": new,
                        "speedup": new / old,
                        "stock_peak_mib": peak(ctrl),
                        "grouped_peak_mib": peak(test),
                        "loss": test["records"][-1]["native"]["loss"],
                        "accuracy": test["records"][-1]["native"]["accuracy"],
                        "state_hash": test["state_hash"],
                    }
                )
                case = mode + "_" + label
                table = doc["tables"][case]
                data = [r for r in doc["samples"] if r["case"] == case]
                expected = [
                    ("grouped" if (c == "B") ^ bool(gpu) else "stock", i, j)
                    for i, order in enumerate(ORDERS)
                    for j, c in enumerate(order)
                ]
                if [(r["opt"], r["group"], r["slot"]) for r in data] != expected or any(
                    not r["ms"] > 0 for r in data
                ):
                    raise ValueError("Invalid sample order")
                vals = {}
                for name in ("stock", "grouped"):
                    metrics = summary([r["ms"] for r in data if r["opt"] == name])
                    if table[name] != metrics:
                        raise ValueError("Changed timing summary")
                    vals.update({name + "_" + k + "_ms": v for k, v in metrics.items()})
                    phase = doc["phases"][case][name]
                    vals[name + "_opt_gpu_ms"] = phase["gpu"]["adamw"]
                    vals[name + "_opt_cpu_ms"] = phase["cpu"].get("adamw", "")
                ratios = []
                for i in range(4):
                    a, b = [
                        median(
                            r["ms"]
                            for r in data
                            if r["group"] == i and r["opt"] == name
                        )
                        for name in ("stock", "grouped")
                    ]
                    ratios.append(a / b)
                if table["groups"] != ratios or table["gain"] != 1 / median(
                    1 / x for x in ratios
                ):
                    raise ValueError("Wrong group ratios")
                paired.append(
                    {
                        **key,
                        "gain": table["gain"],
                        "min_gain": min(ratios),
                        "max_gain": max(ratios),
                        **vals,
                    }
                )
    write(root, "sustained", sustained)
    write(root, "paired", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    with training.saved.recipe():
        report(a.root)
