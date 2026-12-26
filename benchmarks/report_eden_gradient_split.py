"""Report dense Muon derivative effects at equal target counts."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from .eden_matrix import SEEDS, recipe_id
from .report_eden_matrix import write
from .run_eden_matrix import checked, match

ARMS = ("fixed", "mx", "dx", "dw", "both")
EXTRA = {"mx-bf": ("mx", "bf"), "mx-nv": ("mx", "nv"), "nv-mx": ("fixed", "mx")}
METRICS = ("loss", "accuracy_pp", "common_loss", "common_accuracy_pp")


def check_pairing(records):
    match(records)
    for key in ("split_source", "recipe_id", "optim_recipe", "model_spec"):
        if any(record[key] != records[0][key] for record in records):
            raise ValueError("Mismatched " + key)
    seen = {}
    for r in records:
        native = r["records"][0]["native"]
        if seen.setdefault((r["seed"], r["projections"]), native) != native:
            raise ValueError("Changed forward at initialization")


def contrasts(values):
    """Factorial effects using all four NVFP4-forward arms on a single seed."""
    a, b, c, d = (values[k] for k in ("fixed", "dx", "dw", "both"))
    return {
        "dx_only": b - a,
        "dw_only": c - a,
        "both": d - a,
        "interaction": d - b - c + a,
        "dx_mean_effect": ((b - a) + (d - c)) / 2,
        "dw_mean_effect": ((c - a) + (d - b)) / 2,
        "remaining_vs_mx": d - values["mx"],
    }


def cross_effects(v):
    """Average both switch orders to apportion the measured native difference."""
    f_mx = v["nv-mx"] - v["mx"]
    f_nv = v["fixed"] - v["mx-nv"]
    b_mx = v["mx-nv"] - v["mx"]
    b_nv = v["fixed"] - v["nv-mx"]
    return {
        "total": v["fixed"] - v["mx"],
        "forward_at_bf": v["both"] - v["mx-bf"],
        "forward_at_mx": f_mx,
        "forward_at_nv": f_nv,
        "backward_at_mx": b_mx,
        "backward_at_nv": b_nv,
        "forward_mean_effect": (f_mx + f_nv) / 2,
        "backward_mean_effect": (b_mx + b_nv) / 2,
        "interaction": f_nv - f_mx,
    }


def report(root, name="dense32", opt="muon"):
    split = Path(__file__).with_name("eden_gradient_split.py")
    identity = recipe_id()
    fingerprint = hashlib.sha256(split.read_bytes()).hexdigest()
    cross = Path(__file__).with_name("eden_forward_cross.py")
    cross_id = hashlib.sha256(cross.read_bytes()).hexdigest()
    data = []
    for seed in SEEDS:
        for arm in (*ARMS, *EXTRA):
            precision = (
                EXTRA[arm][0] if arm in EXTRA else "mx" if arm == "mx" else "fixed"
            )
            p = root / arm / name / opt / f"{precision}-{seed}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            if "derivative_arm" not in r:
                continue
            if r["derivative_arm"] != arm or r["split_source"] != fingerprint:
                raise ValueError(f"Wrong diagnostic at {p}")
            if r["recipe_id"] != identity:
                raise ValueError("Changed training source")
            if arm in EXTRA and (
                r["cross_source"] != cross_id or r["local_gradient"] != EXTRA[arm][1]
            ):
                raise ValueError("Changed derivative intervention")
            checked(r, name, opt, precision, seed, identity)
            data.append(r)
    check_pairing(data)
    rows = []
    for record in data:
        end = record["records"][-1]
        rows.append(
            {
                "seed": record["seed"],
                "arm": record["derivative_arm"],
                "loss": end["native"]["loss"],
                "accuracy_pp": end["native"]["accuracy"] * 100,
                "common_loss": end["common"]["loss"],
                "common_accuracy_pp": end["common"]["accuracy"] * 100,
                "clip_pct": sum(r.get("clipped", 0) for r in record["records"])
                * 100
                / record["steps"],
            }
        )
    effects = []
    crossed = []
    for seed in SEEDS:
        matched = {r["arm"]: r for r in rows if r["seed"] == seed}
        if matched.keys() >= set(ARMS):
            for key in METRICS:
                effect = contrasts({k: r[key] for k, r in matched.items()})
                effects.append({"seed": seed, "metric": key, **effect})
        if matched.keys() >= {"mx", "fixed", "both", *EXTRA}:
            for key in METRICS:
                effect = cross_effects({k: r[key] for k, r in matched.items()})
                crossed.append({"seed": seed, "metric": key, **effect})
    if rows:
        write(root, "endpoints", rows)
    if effects:
        write(root, "effects", effects)
    if crossed:
        write(root, "forward_effects", crossed)
    return rows, effects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows, effects = report(args.root)
    for arm in (*ARMS, *EXTRA):
        group = [r for r in rows if r["arm"] == arm]
        if group:
            print(
                arm,
                len(group),
                *[
                    round(mean(r[key] for r in group), 6)
                    for key in ("loss", "accuracy_pp", "common_loss")
                ],
            )
    print(f"{len(effects) // 4} complete seed sets")
