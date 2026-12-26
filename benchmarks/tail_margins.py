"""Freeze paired endpoint tolerances on the complete MXFP8 controls only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import stdev

from . import tail_precision as experiment


def controls(root):
    refs = []
    runs = []
    for seed in experiment.SEEDS:
        r = experiment.read(root, "mx", seed)
        runs.append(r)
        if any(
            r[k] != runs[0][k]
            for k in ("tokens", "heldout", "torch", "warm", "lr", "start", "sigma")
        ):
            raise ValueError("Mismatched controls")
        refs.append(
            {
                "seed": seed,
                "hash": sha256((root / f"mx-{seed}.json").read_bytes()).hexdigest(),
                **r["records"][-1]["native"],
            }
        )
    if (
        len({r["init"] for r in runs}) != 4
        or [r["board"] for r in runs[:2]] != [r["board"] for r in runs[2:]]
        or runs[0]["board"] == runs[1]["board"]
    ):
        raise ValueError("Expected four initializations on two fixed boards")
    return {
        "controls": refs,
        "loss": stdev(r["loss"] for r in refs),
        "accuracy": stdev(r["accuracy"] for r in refs),
        "t95_3df": 2.353363,
        "source": experiment.source(),
    }


def check(root, freeze=False):
    path = root / "margins.json"
    result = controls(root)
    if freeze and not path.exists():
        if any(
            (root / f"{arm}-{seed}.json").exists()
            for arm in experiment.ARMS
            if arm != "mx"
            for seed in experiment.SEEDS
        ):
            raise ValueError("Already have candidates")
        with path.open("x") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
    if json.loads(path.read_text()) != result:
        raise ValueError("Control mismatched frozen reference")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=experiment.ROOT)
    print(check(p.parse_args().root, freeze=True))
