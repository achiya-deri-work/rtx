"""Explore short price solves and bias early proposals toward larger deficits."""

import argparse
import json
from pathlib import Path

import torch

from .probe_parallel_qb import run

RECIPES = {
    "short": {"steps": 3},
    "long": {"steps": 8},
    "relax": {"relax": 1.5},
    "strong": {"relax": 1.8},
    "bonus2": {"bonus": 2},
    "bonus5": {"bonus": 5},
    "bonus10": {"bonus": 10},
    "combined": {"relax": 1.5, "bonus": 5},
    "short_combined": {"steps": 3, "relax": 1.5, "bonus": 5},
    "short_bonus": {"steps": 3, "bonus": 5},
    "long_combined": {"steps": 8, "relax": 1.5, "bonus": 5},
}


DISPERSE = {
    "bins512": {"bins": 512},
    "bins1024": {"bins": 1024},
    "bins2048": {"bins": 2048},
    "jitter2": {"jitter": 0.002},
    "jitter5": {"jitter": 0.005},
    "jitter10": {"jitter": 0.01},
    "jitter20": {"jitter": 0.02},
    "jitter50": {"jitter": 0.05},
    "short2": {"steps": 2},
    "short1": {"steps": 1},
    "short3_bins": {"steps": 3, "bins": 1024},
    "short3_jitter": {"steps": 3, "bins": 1024, "jitter": 0.01},
}


LATE = {
    "short": {"steps": 3, "jitter": 0.05},
    "short1": {"steps": 1, "jitter": 0.05},
    "short_bins": {"steps": 3, "jitter": 0.05, "bins": 2048},
    "mix": {"jitter": 0.05, "bins": 2048},
    "late1": {"after": 1, "jitter": 0.05, "bins": 2048},
    "late2": {"after": 2, "jitter": 0.05, "bins": 2048},
    "late3": {"after": 3, "jitter": 0.05, "bins": 2048},
    "late1_short": {"steps": 3, "after": 1, "jitter": 0.05, "bins": 2048},
    "late2_short": {"steps": 3, "after": 2, "jitter": 0.05, "bins": 2048},
    "late1_wide": {"after": 1, "jitter": 0.1, "bins": 4096},
    "late1_short_wide": {"steps": 3, "after": 1, "jitter": 0.1, "bins": 4096},
    "lite": {"after": 1, "jitter": 0.02, "bins": 2048},
}


SMALL = {
    f"qb{steps}_j{j}": {"steps": steps, "bins": 2048, "jitter": j / 1000}
    for steps in (1, 2, 3)
    for j in (0, 5, 20, 100)
}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--disperse", action="store_true")
    p.add_argument("--late", action="store_true")
    p.add_argument("--small", action="store_true")
    a = p.parse_args()
    recipes = (
        SMALL if a.small else LATE if a.late else DISPERSE if a.disperse else RECIPES
    )
    if a.out.exists():
        p.error("Choose fresh output")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        data = torch.load(a.src, map_location="cuda", weights_only=True)
        result = run(data, ["1", "4", *recipes], a.reverse, True, recipes)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
