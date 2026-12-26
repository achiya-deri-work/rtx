"""Remeasure E32 projection and shared expert finalists on compiled graphs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import tune_situ_h128_front as front


def run(screen, reverse):
    raw = screen.read_bytes()
    study = json.loads(raw)
    if (study["device"], study["torch"]) != (
        str(torch.cuda.get_device_properties(0).uuid),
        str(torch.__version__),
    ):
        raise ValueError("The screen must match the measurement board and Torch")
    results = {}
    roles = ("out", "qkv", "shared")
    for role in roles[::-1] if reverse else roles:
        results[role] = front.directions(
            32, study["tokens"], 512, role, study["selected"], mx_first=reverse
        )
    return {
        "screen_hash": sha256(raw).hexdigest(),
        "device": study["device"],
        "tokens": study["tokens"],
        "reverse": reverse,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    front.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = run(args.screen, args.reverse)
    with args.out.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
