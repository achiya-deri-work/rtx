"""Balance all three E32 writer construction slots within each device."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_e32_tail_pack as driver

task = driver.task
pack = driver.pack


def run(idx, reverse, shift):
    assert shift in (1, 2)
    keys = pack.KEYS[shift:] + pack.KEYS[:shift]
    orders = {i: list(pack.order(i, reverse)) for i in range(-1, 4)}
    with (
        patch.object(pack, "KEYS", keys),
        patch.object(pack, "order", lambda i, rev: orders[i]),
    ):
        data = driver.run(idx, reverse, False)
    data.update(rotation=shift, rotation_driver=task.signature(Path(__file__)))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("shift", type=int, choices=(1, 2))
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0, 5) if a.reverse else (5, 0):
            dst = a.out / f"r{a.shift}_{i}gpu{int(a.reverse)}.json"
            if dst.exists():
                raise FileExistsError(dst)
            d = run(i, a.reverse, a.shift)
            with dst.open("x") as f:
                json.dump(d, f, allow_nan=False)
