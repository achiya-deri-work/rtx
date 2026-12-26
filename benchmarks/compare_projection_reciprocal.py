"""Repeat GPU 0's winning K512 pack configuration on both HOME GPUs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_projection_burst as shared
from . import probe_projection_reciprocal as study

FIXED = (4, 7168, 4, 3)


def run(path, reverse):
    bits = study.check_domain()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(shared, "burst", study),
        patch.object(shared, "choose", return_value=shared.name(FIXED)),
    ):
        result = shared.run(path, reverse)
    assert result["choice"] == FIXED
    source = Path(__file__)
    result["source"][source.name] = sha256(source.read_bytes()).hexdigest()
    return dict(result, inverse_bits=bits)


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
