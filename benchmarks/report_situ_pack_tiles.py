"""Generate the layer and paired pack ablations from complete graph timings."""

import argparse
import csv
import json
from pathlib import Path

from .score_nvfp4_goal import score


def report(root):
    rows = []
    studies = (
        ("dyslot", "dydirect", "dymodule")
        if (root / "dydirect0.json").is_file()
        else ("tile_layer", "partner_layer", "reg_tile", "row_layer", "winners")
    )
    for label in studies:
        winners = label in ("winners", "dymodule")
        for gpu in (0,) if label == "row_layer" else (0, 1):
            name = label + str(gpu)
            for case in json.loads((root / f"{name}.json").read_text())["rows"]:
                for control in ("nv", "mx"):
                    r = case
                    if control == "nv":
                        source = case["before" if winners else "base"]
                        groups = [
                            [
                                ["mx" if tag in ("base", "before") else "nv", *times]
                                for tag, *times in group
                            ]
                            for group in source["groups"]
                        ]
                        r = dict(source, shape=case["shape"], groups=groups)
                    for s in score(name, r):
                        if control == "nv":
                            s["target"] = 1
                            j = ("forward", "backward", "joint").index(s["phase"])
                            s["groups_at_target"] = sum(
                                pair[j] >= 1 for pair in r["ratios"]
                            )
                        if winners:
                            cfg = case["schedules"]["after"]["config"]
                            left, right = cfg["x_tile"], cfg["z_tile"]
                        else:
                            left, right = case["configs"][case["chosen"]]
                        rows.append(
                            {
                                "control": control,
                                "first_tile": left,
                                "second_tile": right,
                                **{
                                    k.replace("mx_", "control_").replace(
                                        "nv_", "trial_"
                                    ): v
                                    for k, v in s.items()
                                },
                            }
                        )
    with (root / "layers.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
