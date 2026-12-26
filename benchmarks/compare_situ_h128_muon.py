"""Interleaved H128 decoder updates with exact CuTe Muon for both formats."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .compare_situ_published_model import compare, make_ids, settings
from .situ_h128_muon import Schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experts", type=int, choices=(64, 128), required=True)
    parser.add_argument("--control", choices=("batched", "mx"), default="batched")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--seed", type=int, default=711)
    parser.add_argument("--repeats", type=int, default=32)
    a = parser.parse_args()
    if a.repeats < 1 or a.output.exists():
        parser.error("Expected positive repeats and new output file")
    a.depth = 4
    a.batch = 16 if a.experts == 128 else 8
    a.seq = 512
    a.wide = True
    a.steps = 12 + 16 * a.repeats
    a.opt = "muon"
    a.profile = True
    schedule = Schedule(gram_k=32)
    a.schedules = (schedule, schedule)
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = make_ids(
            a, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
        )
        report = compare(a, ids)
    report["schedule"] = asdict(schedule)
    report["router"] = "wide"
    with a.output.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
