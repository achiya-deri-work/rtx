"""Run the tuned training path on the original D512 corpus and validation code."""

import argparse
import json
import time
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_tail_fast as perf

job, batch = perf.job, perf.batch


def train(mode, seed, dest):
    """Retain the original B8 readouts on references to the live trainable weights."""
    if dest.exists():
        raise FileExistsError(dest)
    arm = "pre" if mode == "nv" else "mx"
    control = batch.read(arm, seed)
    if job.board() != control["board"]:
        raise ValueError("Different board")
    ids = batch.data()
    metrics = job.metrics
    training = None
    plans = {}

    def optimizer(model, masters):
        nonlocal training
        opt = batch.train.h.heads(model, masters)
        training = deepcopy(model, {id(p): p for p in model.parameters()})
        rng = torch.cuda.get_rng_state()
        plans.update(perf.layers.apply(training, mode, 8192, True))
        perf.layers.compile_common(
            training, {"triton.cudagraphs": False, "fallback_random": True}, fused=True
        )
        if not rng.equal(torch.cuda.get_rng_state()) or not all(
            a is b
            for a, b in zip(training.parameters(), model.parameters(), strict=True)
        ):
            raise ValueError("Changed weights or stochastic stream during preparation")
        opt.step = lambda: perf.fast.step(opt, fast_norm=True)
        return opt

    def dispatch(model, tokens):
        return metrics(training if model.training else model, tokens)

    started = time.monotonic()
    with (
        batch.recipe(arm),
        patch.object(job, "optimizer", optimizer),
        patch.object(job, "metrics", dispatch),
    ):
        record = job.train(batch.CONFIG, arm, seed, ids)
    for key in (
        "init",
        "matrices",
        "tokens",
        "heldout",
        "warm",
        "lr",
        "start",
        "steps",
        "torch",
        "source",
        "rng",
        "policy",
    ):
        if record[key] != control[key]:
            raise ValueError(("Different recipe", key))
    if (
        record["records"][0] != control["records"][0]
        or record["final"] == record["init"]
    ):
        raise ValueError("Invalid starting readout or weights")
    records = record["records"]
    if [r["step"] for r in records] != list(range(0, 1501, 50)):
        raise ValueError("Incomplete learning curve")
    steady = [r for r in records if r["step"] > 200]
    record.update(
        plans=plans,
        mode=mode,
        implementation=perf.source(),
        harness=sha256(Path(__file__).read_bytes()).hexdigest(),
        elapsed=time.monotonic() - started,
        steady_tps=8192 * 50 * len(steady) / sum(r["seconds"] for r in steady),
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x") as f:
        json.dump(record, f, indent=1, allow_nan=False)
    print(
        "VERIFIED", mode, seed, record["steady_tps"], records[-1]["native"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("mode", choices=("mx", "nv"))
    p.add_argument("--seed", type=int, choices=batch.study.SEEDS, required=True)
    args = p.parse_args()
    batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), batch.mixed.experiment():
        train(args.mode, args.seed, args.dest)
