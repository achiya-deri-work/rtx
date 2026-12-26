"""Six fresh seeds to check only the input norm correction in V."""

import argparse
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from . import eden_value_probe as probe
from .report_eden_matrix import write
from .run_eden_matrix import match

COHORTS = ((714, 715, 716), (717, 718, 719))
ARMS = ("control", "x")


def train(root, cohort, tokens):
    with (
        patch.object(probe, "SEEDS", COHORTS[cohort]),
        patch.object(probe, "ARMS", ARMS),
    ):
        probe.run(root, "gain", tokens)


def report(root):
    rows = []
    records = []
    for cohort, seeds in enumerate(COHORTS):
        for seed in seeds:
            pair = []
            for arm in ARMS:
                r = json.loads((root / "gain" / arm / f"fixed-{seed}.json").read_text())
                probe.validate(r, "gain", arm, seed)
                records.append(r)
                pair.append(r)
            for a, b in zip(pair[0]["records"], pair[1]["records"], strict=True):
                row = {"cohort": cohort, "seed": seed, "step": a["step"]}
                for mode in ("native", "common"):
                    for stat, scale in (("loss", 1), ("accuracy", 100)):
                        name = mode + "_" + stat
                        row["control_" + name] = a[mode][stat] * scale
                        row["x_" + name] = b[mode][stat] * scale
                        row["delta_" + name] = (b[mode][stat] - a[mode][stat]) * scale
                rows.append(row)
    match(records)
    write(root, "confirm", rows)
    for key in rows[-1]:
        if key.startswith("delta_"):
            values = [row[key] for row in rows if row["step"] == records[0]["steps"]]
            print(key, round(mean(values), 7), [round(x, 6) for x in values])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cohort", type=int, choices=range(len(COHORTS)))
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    if a.cohort is None:
        report(a.out)
    else:
        train(a.out, a.cohort, a.tokens)
