"""Check the matched O-projection schedule replays against same-revision controls."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from .report_eden_training import compare, read


def pairs(root, original, optimizer):
    for seed in (711, 712, 713):
        key = Path(optimizer) / f"fixed-{seed}.json"
        old = read(original / key)
        base = read(root / "stack" / key)
        new = read(root / "compact_o" / "stack" / key)
        if "out_proj_schedule" in base or new.get("out_proj_schedule") != {
            "dw_tile": "64x128",
            "join": True,
            "fused_peaks": True,
            "k128": True,
            "joint_dy": True,
        }:
            raise ValueError("Expected original and compact O schedules")
        for candidate in (old, new):
            if candidate["records"][0]["native"] != base["records"][0]["native"]:
                raise ValueError("Initial NVFP4 readout mismatch")
            if any(candidate[k] != base[k] for k in base if k != "records"):
                raise ValueError("Mismatched training controls")
        run = compare(base, new)
        repeat = compare(old, base)
        yield {
            "optimizer": base["optimizer"],
            "seed": seed,
            "base_loss": run["mx_loss"],
            "compact_loss": run["nv_loss"],
            "loss_gap": run["loss_gap"],
            "common_gap": run["common_gap"],
            "accuracy_gap_pp": run["accuracy_gap_pp"],
            "repeat_loss_gap": repeat["loss_gap"],
            "base_tps": run["mx_tps"],
            "compact_tps": run["nv_tps"],
            "base_peak_gib": run["mx_peak_gib"],
            "compact_peak_gib": run["nv_peak_gib"],
            "base_grad_norm": base["records"][-1]["grad_norm_mean"],
            "compact_grad_norm": new["records"][-1]["grad_norm_mean"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--original", type=Path, default=Path("docs/nvfp4_goal/stack"))
    args = parser.parse_args()
    rows = []
    for optimizer in ("", "muon"):
        group = list(pairs(args.root, args.original, optimizer))
        print(
            group[0]["optimizer"],
            {
                k: round(mean(r[k] for r in group), 6)
                for k in group[0]
                if k not in ("optimizer", "seed")
            },
        )
        rows.extend(group)
    with (args.root / "matches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
