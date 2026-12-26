"""Confirm unclustered K512 launch at both depths on each HOME GPU."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_projection_burst as shared
from . import probe_projection_launch as study

FIXED = (0, 1, -1, -1)


def run(path, reverse):
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(shared, "burst", study),
        patch.object(shared, "choose", return_value=shared.name(FIXED)),
    ):
        result = shared.run(path, reverse)
    assert result["choice"] == FIXED
    source = Path(__file__)
    result["source"][source.name] = sha256(source.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    report = run(a.screen, a.reverse)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
