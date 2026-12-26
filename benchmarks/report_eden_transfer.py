"""Checkpoint-level differences with rotation signs averaged inside the checkpoint."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from . import evaluate_eden_transfer as ev


def report(out):
    rows = []
    for name in ev.saved.NAMES:
        for opt in ev.saved.OPTS:
            for seed in ev.saved.SEEDS:
                key = ev.saved.key(name, opt, seed)
                file = out / ("quality-" + key + ".json")
                r = json.loads(file.read_text())
                meta = json.loads(
                    (
                        ev.saved.record_path(out, name, opt, seed).parent
                        / f"{key}.json"
                    ).read_text()
                )
                if r["source"] != ev.source() or meta != r["meta"]:
                    raise ValueError("Mismatched experiment")
                s = r["scores"]
                if s["nv"] != s["0_46"] or not all(
                    len(v["batches"]) == 16 for v in s.values()
                ):
                    raise ValueError("Control or target count changed")
                labels = {
                    k: [k] for k in ("nv", "mx", "linear_bf16", "bf16", "fit", "0_6")
                }
                for f in ("6", "46"):
                    labels["rht" + f] = [f"{d}_{f}" for d in ev.DRAWS]
                row = {"name": name, "opt": opt, "seed": seed}
                for metric in ("loss", "accuracy", "expert_overlap"):
                    if metric == "expert_overlap" and name != "moe82":
                        for key in labels:
                            row[key + "_" + metric] = None
                        continue
                    for label, keys in labels.items():
                        row[label + "_" + metric] = mean(
                            mean(s[k][metric])
                            if metric == "expert_overlap"
                            else s[k][metric]
                            for k in keys
                        )
                row["rotate6"] = row["rht6_loss"] - row["0_6_loss"]
                row["rotate46"] = row["rht46_loss"] - row["nv_loss"]
                row["interaction"] = row["rotate46"] - row["rotate6"]
                row["fit_delta"] = row["fit_loss"] - row["nv_loss"]
                rows.append(row)
    with (out / "effects.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for name in (*ev.saved.NAMES, "all"):
        for opt in (*ev.saved.OPTS, "all"):
            sample = [
                r
                for r in rows
                if name in (r["name"], "all") and opt in (r["opt"], "all")
            ]
            print(
                name,
                opt,
                *(
                    f"{k}={mean(r[k] for r in sample):+.6f}"
                    for k in (
                        "nv_loss",
                        "0_6_loss",
                        "rht46_loss",
                        "rht6_loss",
                        "interaction",
                        "fit_delta",
                    )
                ),
                "fit wins",
                sum(r["fit_delta"] < 0 for r in sample),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ev.saved.OUT)
    report(parser.parse_args().out)
