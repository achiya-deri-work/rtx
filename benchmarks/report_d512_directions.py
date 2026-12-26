"""Audit D512 precision pairs and split phase targets without averaging away misses."""

import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median, quantiles

from . import compare_d512_directions as study
from . import compare_d512_panels as panels
from .report_tail_thorough import timings

ROOT = study.ROOT
CASES = ("d512-m8-1", "d512-m16-1", "d512-m32-0")


def verify(record, role, tokens, reverse):
    groups = record["groups"]
    labels = ("mx", "nv")[:: -1 if reverse else 1]
    expected = [[labels[v == "B"] for v in order] for order in study.pair.ORDERS]
    if (
        [[s[0] for s in g] for g in groups] != expected
        or (role != "panels" and record["role"] != role)
        or (role != "panels" and record["tokens"] != tokens)
        or record["replays_per_sample"] != 12
        or not all(t > 0 for g in groups for row in g for t in row[1:])
    ):
        raise ValueError("Incorrect timing sequence")
    if role in ("experts", "panels"):
        meta = (
            record["experts"]
            if role == "experts"
            else {k: record[k] for k in ("shape", "mx", "nv")}
        )
        width = 128 if tokens == 32768 else 256
        _, nv, _, plan = study.moe.config(0)
        # The original panel measurements predate the half-panel option.
        meta = {**meta, "nv": {"half_panel": False, **meta["nv"]}}
        if meta != {
            "shape": [32, tokens // 8, 4, 512, 128],
            "mx": plan["mx"],
            "nv": plan["nv"]
            if role == "experts"
            else asdict(nv) | {"dx_panel": width, "down_panel": width},
        }:
            raise ValueError("Incorrect expert bank")
    for label in labels:
        checks = record["checks"][label][1]
        if len(checks) != {"out": 3, "qkv": 4, "situ": 5, "experts": 5, "panels": 5}[
            role
        ] or not all(c > 0.85 and 0 <= e < 0.6 for c, e in checks):
            raise ValueError("Numerical screen failed")
    ratios, speed = study.pair.speed(groups)
    low = [min(col) for col in zip(*ratios, strict=True)]
    limits = [1.35, 1.2 if role in ("qkv", "out") else 1.35]
    passed = [x >= y for x, y in zip(low[:2], limits, strict=True)]
    if role == "panels":
        if (
            ratios != record["ratios"]
            or speed != record["speed"]
            or record["matched_draws"] != [321, 322]
        ):
            raise ValueError("Invalid panel result")
    elif (ratios, speed, low, passed) != tuple(
        record[k] for k in ("ratios", "speed", "minimum", "passed")
    ):
        raise ValueError("Inconsistent score")
    result = {"role": role, "tokens": tokens, "pass_both": all(passed)}
    for i, phase in enumerate(("forward", "backward", "joint")):
        result[phase] = speed[i]
        result[phase + "_min"] = low[i]
        if i < 2:
            result[phase + "_pass"] = passed[i]
        for label in labels:
            sample = [v[i + 1] for g in groups for v in g if v[0] == label]
            q = quantiles(sample, n=100, method="inclusive")
            if record["ms"][label][i] != median(sample):
                raise ValueError("Incorrect phase median")
            for k, v in ((50, median(sample)), (95, q[94]), (99, q[98])):
                result[f"{label}_{phase}_p{k}_us"] = v * 1000
    return result


def run():
    rows = []
    for name in CASES:
        control = ROOT.parent / (name + ".json")
        ref, plans, hashes = study.frozen.load(control, ROOT / "trials" / name)
        cfg = ref["setup"]
        step = timings(name, ROOT / "lt" / control.name, ref, plans, hashes)
        for role in study.ROLES:
            path = ROOT / "directions" / f"{name}-{role}.json"
            record = json.loads(path.read_text())
            ident = record["identity"]
            if (
                ident["board"] != ref["board"]
                or ident["torch"] != ref["torch"]
                or ident["trials"] != hashes
                or ident["reference"] != study.frozen.digest(control)
                or ident["source"] != study.frozen.digest(Path(study.__file__))
            ):
                raise ValueError(("Mismatched inputs", path))
            for filename, h in ident["dependencies"].items():
                directory = (
                    "rtx" if filename == "experimental_situ_moe.py" else "benchmarks"
                )
                if study.frozen.digest(Path(directory) / filename) != h:
                    raise ValueError(("Changed source", filename))
            row = verify(record, role, cfg["batch"] * 512, cfg["reverse"])
            print(
                name,
                role,
                *(round(row[k], 4) for k in ("forward", "backward", "joint")),
                row["pass_both"],
            )
            rows.append(
                {
                    "case": name,
                    "dense_model_ratio": step["ratio"] if role != "experts" else "",
                    **row,
                }
            )
        if cfg["batch"] >= 32:
            rec = json.loads((ROOT / "directions" / f"{name}-panels.json").read_text())
            if (
                rec["trials"] != hashes
                or rec["reference"] != study.frozen.digest(control)
                or rec["source"] != study.frozen.digest(Path(panels.__file__))
                or rec["board"] != ref["board"]
            ):
                raise ValueError("Invalid panel inputs")
            row = verify(rec, "panels", cfg["batch"] * 512, cfg["reverse"])
            rows.append({"case": name, "dense_model_ratio": "", **row})
            print(name, "panels", row["forward"], row["backward"], row["pass_both"])
    with (ROOT / "directions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    with study.perf.batch.mixed.experiment():
        run()
