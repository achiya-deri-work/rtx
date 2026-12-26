"""Recheck the three E128 seeds and separate the routing and precision contrasts."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from .report_router_condition import report, write


def compare(folder, precision):
    target = 1.25 if precision else 1.0
    contrasts = ("mx", "nv") if precision else ("base", "offset_one")
    rows = []
    layers = []
    for seed in (741, 742, 743):
        if precision:
            stem = "both" if seed == 741 else f"m{seed}"
        else:
            stem = "biasone" if seed == 741 else f"r{seed}"
        summaries, late, trajectory = report(folder, stem)
        for board, opt in enumerate(("adamw", "muon")):
            source = folder / f"{stem}{board}.json"
            d = json.loads(source.read_bytes())
            assert (d["seed"], d["opt"], tuple(d["keys"])) == (seed, opt, contrasts)
            times = d["late_speed"]
            row = {
                "file": source.name,
                "opt": opt,
                "seed": seed,
                "speed": times["speed"],
                "min_group": min(times["groups"]),
                "groups_at_target": sum(x >= target for x in times["groups"]),
            }
            for k in contrasts:
                final_state = d["states"][-1][k]
                for layer, (gain, bias) in enumerate(final_state["gains"]):
                    assert gain > 0
                    layers.append(
                        {
                            "opt": opt,
                            "seed": seed,
                            "key": k,
                            "layer": layer,
                            "gain": gain,
                            "bias": bias,
                        }
                    )
                (final,) = (r for r in late if (r["opt"], r["key"]) == (opt, k))
                (summary,) = (r for r in summaries if (r["opt"], r["key"]) == (opt, k))
                for name in ("rounds", "surplus", "mass", "gap"):
                    row[f"{k}_mean_{name}"] = summary[name]
                (end,) = (
                    r
                    for r in trajectory
                    if (r["opt"], r["key"], r["step"]) == (opt, k, 3000)
                )
                for field in (
                    "loss",
                    "error_pct",
                    "ms_p50",
                    "ms_p95",
                    "ms_p99",
                    "resident_bytes",
                    "setup_peak_extra_bytes",
                ):
                    row[f"{k}_{field}"] = final[field]
                for field in (
                    "train_s_since_12",
                    "gain",
                    "bias",
                    "rounds",
                    "surplus",
                    "gap",
                ):
                    row[f"{k}_{field}"] = end[field]
            left, right = contrasts
            row["delta_loss"] = row[f"{right}_loss"] - row[f"{left}_loss"]
            row["delta_error_pp"] = row[f"{right}_error_pct"] - row[f"{left}_error_pct"]
            if precision:
                row.update(common_delta_loss=None, common_delta_error_pp=None)
                if seed != 741:
                    loss, acc = d["nv_weights_mx_readout"]
                    row.update(
                        common_delta_loss=loss - row["mx_loss"],
                        common_delta_error_pp=100 * (1 - acc) - row["mx_error_pct"],
                    )
            rows.append(row)
    name = "precision" if precision else "router"
    write(folder / f"{name}_seeds.csv", rows)
    write(folder / f"{name}_layers.csv", layers)
    for opt in ("adamw", "muon"):
        group = [r for r in rows if r["opt"] == opt]
        print(
            name,
            opt,
            "median speed",
            round(median(r["speed"] for r in group), 5),
            "groups",
            sum(r["groups_at_target"] for r in group),
            "/12",
        )
        for field in ("loss", "error_pct", "ms_p50"):
            print(
                field,
                *(round(mean(r[f"{k}_{field}"] for r in group), 6) for k in contrasts),
            )
        if precision:
            print(
                "common error delta",
                mean(r["common_delta_error_pp"] for r in group if r["seed"] != 741),
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--precision-only", action="store_true")
    args = p.parse_args()
    compare(args.folder, True)
    if not args.precision_only:
        compare(args.folder, False)
