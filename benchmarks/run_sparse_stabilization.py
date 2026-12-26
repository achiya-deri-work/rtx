"""Run paired end-to-end sparse normalization controls on one GPU per optimizer."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

VARIANTS = {
    "rms": [],
    "tanhnorm": ["--prenorm", "tanhnorm"],
    "dyt": ["--prenorm", "dyt"],
    "derf": ["--prenorm", "derf"],
    "rms-noqk": ["--no-qk"],
    "rms-sink": ["--sink"],
    "affine": ["--prenorm", "affine"],
}
SEEDS = (711, 712, 713)
ARMS = ("bf16", "mx", "fixed")


def result(root, muon, variant, arm, seed):
    return (
        root
        / "sparse"
        / ("muon" if muon else "")
        / (variant if variant != "rms" else "")
        / f"{arm}-{seed}.json"
    )


def complete(path):
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    if data["steps"] != 600:
        raise ValueError(f"Different step count at {path}")
    return data["records"][-1]["step"] == 600


def run(root, muon, variants):
    for variant in variants:
        for arm in reversed(ARMS) if muon else ARMS:
            seeds = [
                str(seed)
                for seed in SEEDS
                if not complete(result(root, muon, variant, arm, seed))
            ]
            if not seeds:
                continue
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.train_eden_projection",
                str(root),
                arm,
                "--stack",
                "--sparse",
                *VARIANTS[variant],
                "--seeds",
                *seeds,
            ]
            if muon:
                cmd.append("--muon")
            print("RUN", variant, arm, *seeds, flush=True)
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--muon", action="store_true")
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    args = parser.parse_args()
    run(args.root, args.muon, args.variants)
