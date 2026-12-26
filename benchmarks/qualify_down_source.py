"""Direct interleaved MXFP8 comparison for reconstructed down dW."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from . import compare_down_source as screen


def ratios(record):
    assert record["replays_per_sample"] == 16
    labels = record["labels"]
    assert labels in (["mx", "z"], ["z", "mx"])
    orders = tuple(
        "".join("AB"[labels.index(row[0])] for row in group)
        for group in record["groups"]
    )
    assert orders == screen.ORDERS
    return {
        part: [
            median(t[i] for t in group if t[0] == "mx")
            / median(t[i] for t in group if t[0] == "z")
            for group in record["groups"]
        ]
        for i, part in enumerate(("fwd", "bwd", "total"), 1)
    }


def run(reverse):
    plan = (screen.experiment.trace.phase.ROOT / "d512" / "plans.json").read_bytes()
    cfg = json.loads(plan)["situ"]
    schedule = screen.src.eden.SiTUSchedule(**cfg["nv"])
    args, _, _, dy = screen.bench.inputs(screen.shape)
    fns = {
        "mx": lambda *a: screen.bench.saved_situ(*a, **cfg["mx"]),
        "z": lambda *a: screen.src.situ(*a, schedule, "z"),
    }
    labels = ["z", "mx"] if reverse else ["mx", "z"]
    graphs = {k: screen.capture(fns[k], args, dy) for k in labels}
    for f, b, y, g in graphs.values():
        f.replay()
        b.replay()
        assert all(v.isfinite().all() for v in (y, *g))
    record = screen.bench.measure(graphs, labels, replays=16)
    record["labels"] = labels
    record["ratios"] = ratios(record)
    record["device"] = str(torch.cuda.get_device_properties(0).uuid)
    record["torch"] = str(torch.__version__)
    record["plan"] = sha256(plan).hexdigest()
    record["source"] = {
        **screen.experiment.hashes(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (__file__, screen.__file__, screen.bench.measure.__code__.co_filename),
            )
        },
    }
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    screen.experiment.train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()), screen.src.study():
        result = run(args.reverse)
    with args.path.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(result["ratios"])
