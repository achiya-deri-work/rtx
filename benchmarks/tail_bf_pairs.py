"""Complete the BF16 two-projection comparisons for the four-block tail."""

import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_grid as grid

PAIRS = {f"bf16_{r}4": grid.job.P(r, "bf16", 4) for r in ("vo", "vd", "od")}


def source():
    return sha256(Path(__file__).read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(711, 712))
    p.add_argument("--root", type=Path, default=grid.ROOT)
    a = p.parse_args()
    grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), patch.dict(grid.job.POLICIES, PAIRS):
        for depth in (16, 8):
            for arm in PAIRS:
                if depth == 8 and arm == "bf16_od4":
                    continue
                grid.run(a.root, a.seed, depth, 8, arm, extra=source())
