"""Audit registered, live-update H128 trials and preserve separate phase gates."""

import csv
import json
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
from statistics import median

from .profile_situ_large_banks import registered
from .score_nvfp4_goal import quantile

ROOT = Path("docs/nvfp4_goal/published_grid")


def phases(x):
    f, b, u, total = x
    if any(not isfinite(v) or v <= 0 for v in x) or abs(f + b + u - total) > 0.00001:
        raise ValueError("Bad phase timings")
    return (f, b, u, total, f + b)


def verify(r, e, gpu, cross):
    shape, base, mx = registered({64: 6, 128: 3}[e])
    plan = replace(
        base, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
    )
    order = "registered" if e == 128 else "registered_forward"
    if (
        r["optimizer"] != ("muon" if gpu ^ cross else "adamw")
        or r["reverse"] != bool(gpu)
        or r["shape"] != list(shape)
        # This archive predates half_panel. Only its absent, disabled
        # value is compatible. Keep every other schedule field mandatory.
        or {"half_panel": False, **r["nv"]} != asdict(plan)
        or {"half_panel": False, **r["base"]} != asdict(base)
        or r["variants"] != {order: r["nv"]}
        or r["mx"] != json.loads(json.dumps(mx.to_dict()))
    ):
        raise ValueError("Wrong control or candidate")
    if set(r["checks"]) != {"nv", "mx", order} or any(
        len(v) != 5 or any(not (0.85 < c <= 1.001 and 0 <= err < 0.6) for c, err in v)
        for v in r["checks"].values()
    ):
        raise ValueError("Failed reference check")
    for arm in ("nv", "mx"):
        record = r[arm + "_pair"]
        groups = record["groups"]
        if len(groups) != 4 or any(
            set(g) != {arm, "publish"} or any(len(v) != 4 for v in g.values())
            for g in groups
        ):
            raise ValueError("Wrong sample counts")

        def times(key, i, g):
            return [phases(t)[i] for t in g[key]]

        phase_names = ("forward", "backward", "optimizer", "update", "forward_backward")
        for i, name in enumerate(phase_names):
            ratios = [
                median(times(arm, i, g)) / median(times("publish", i, g))
                for g in groups
            ]
            speed = 1 / median(1 / r for r in ratios)
            if i < 4 and (
                ratios != [x[i] for x in record["ratios"]]
                or speed != record["speedup"][i]
            ):
                raise ValueError("Incorrect phase ratio")
            row = {
                "experts": e,
                "gpu": gpu,
                "optimizer": r["optimizer"],
                "control": arm,
                "phase": name,
                "speed": round(speed, 6),
                "minimum": round(min(ratios), 6),
                "groups_passing": sum(v >= 1.35 for v in ratios)
                if i < 2 and arm == "mx"
                else "",
                "samples_per_arm": 16,
            }
            for key in (arm, "publish"):
                values = [v for g in groups for v in times(key, i, g)]
                for p in (50, 95, 99):
                    v = quantile(values, p / 100)
                    if i < 4 and v != record["ms"][key][i][(50, 95, 99).index(p)]:
                        raise ValueError("Bad percentile")
                    label = "control" if key == arm else "new"
                    row[f"{label}_p{p}_us"] = round(v * 1000, 3)
            yield row


def report():
    rows = []
    for e in (64, 128):
        for cross in (0, 1):
            for gpu in (0, 1):
                source = ROOT / f"reg{e}{'cross' if cross else ''}{gpu}.json"
                r = json.loads(source.read_text())
                sample = list(verify(r, e, gpu, cross))
                if "intervening_bytes" in r:
                    raise ValueError("Expected direct reuse")
                rows.extend(sample)
                for arm in ("mx", "nv"):
                    print(
                        source.stem,
                        r["optimizer"],
                        arm,
                        " ".join(
                            f"{a['speed']:.4f}/{a['minimum']:.4f}"
                            for a in sample
                            if a["control"] == arm
                        ),
                    )
    cold = []
    for e, gpu in ((64, 0), (128, 1)):
        r = json.loads((ROOT / f"cold{e}{gpu}.json").read_text())
        if r["intervening_bytes"] != 256 * 1024**2:
            raise ValueError("Expected 256 MiB scratch")
        cold.extend(verify(r, e, gpu, 0))
    for file, records in (("timings.csv", rows), ("pressure.csv", cold)):
        with (ROOT / file).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    report()
