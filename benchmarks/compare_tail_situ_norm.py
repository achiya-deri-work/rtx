"""Direct interleaved NVFP4 versus MXFP8 timings after both SiTU prenorms."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_tail_situ_norm as study
from .compare_fused_situ_eden import measure


def compare(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    ref = study.full.report.read(reference)
    if ref["board"] != study.perf.job.board():
        raise ValueError("Different board")
    # Run the same changed-input and saved-tensor checks, retaining the final
    # replay graphs. The benchmark closure resets both input seeds per format.
    graphs = {}
    keep = {}
    original = study.capture

    def capture(fn, args, dy):
        # CUDA graph replay reads the original argument addresses.
        keep[mode] = (*args, dy)
        return original(fn, args, dy)

    def collect(arms, labels, replays):
        graphs[mode] = arms["fused"]

    with (
        patch.object(study, "measure", collect),
        patch.object(study, "capture", capture),
    ):
        for mode in ref["models"]:
            study.stage(ref, mode)
    if not all(torch.equal(a, b) for a, b in zip(keep["nv"], keep["mx"], strict=True)):
        raise ValueError("Unmatched activation, gradient or weights")
    result = {
        "control": sha256(reference.read_bytes()).hexdigest(),
        "situ_source": study.source(),
        "driver": sha256(Path(__file__).read_bytes()).hexdigest(),
        "board": ref["board"],
        "timing": measure(graphs, tuple(graphs), replays=16),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    study.perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), study.perf.batch.mixed.experiment():
        compare(args.reference, args.dest)
