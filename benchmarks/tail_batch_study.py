"""Matched 4K vs 8K training with identical 4K readout geometry and tokens."""

import argparse
import json
import time
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import tail_mixed_study as mixed
from .report_tail_mixed import read as reference

study, job, train = mixed.study, mixed.job, mixed.train
DEST = study.ROOT / "batch"
CASES = ("mx", "pre", "vo")
CONFIG = SimpleNamespace(depth=16, batch=16, seq=512, steps=1500, interval=50)


def source():
    return sha256(Path(__file__).read_bytes() + mixed.source().encode()).hexdigest()


class Stream:
    """Support the trainer's two data slices without changing the held-out batches."""

    def __init__(self, original):
        if original.shape != (3016, 8, 513) or not original.is_contiguous():
            raise ValueError(
                "Expected the original 3,000 training and 16 validation batches"
            )
        self.training = original[:3000].view(1500, 16, 513)
        self.validation = original[3000:]

    def __getitem__(self, index):
        if isinstance(index, slice):
            if index == slice(None, 1500):
                return self.training
            if index == slice(1500, None):
                return self.validation
            raise ValueError("Unexpected split")
        if not -1516 <= index < 1516:
            raise IndexError(index)
        i = index % 1516
        return self.training[i] if i < 1500 else self.validation[i - 1500]


class Replay(job.replay.Replay):
    def __init__(self, step, example, warmup=8):
        if step.__name__ == "evaluate":
            example = example[:8]
        super().__init__(step, example, warmup)


def data():
    return Stream(job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False))


@contextmanager
def recipe(arm):
    if arm not in CASES:
        raise ValueError(arm)
    with (
        study.recipe(),
        mixed.policy(None, "vo") if arm == "vo" else nullcontext(),
        patch.object(job, "optimizer", train.h.heads),
        patch.object(job.replay, "Replay", Replay),
    ):
        yield


def path(arm, seed):
    return DEST / arm / f"{seed}.json"


def validate(r, arm, seed):
    ref, identity = reference(arm, seed)
    for key in (
        "name",
        "seed",
        "init",
        "matrices",
        "tokens",
        "heldout",
        "board",
        "torch",
        "lr",
        "start",
        "sigma",
        "policy",
        "depth",
        "source",
    ):
        if r[key] != ref[key]:
            raise ValueError((key, arm, seed))
    if (r["arm"], r["worker"], r["control"], r["steps"], r["warm"], r["batch"]) != (
        arm,
        source(),
        identity,
        1500,
        150,
        16,
    ):
        raise ValueError("Unmatched batch study")
    if r["records"][0] != ref["records"][0] or r["final"] in (
        ref["final"],
        ref["init"],
    ):
        raise ValueError("Changed initial readout or inactive training")
    if [v["step"] for v in r["records"]] != list(range(0, 1501, 50)):
        raise ValueError("Incomplete training")
    for v in r["records"][1:]:
        if (
            not 0 < v["grad_norm"] <= v["max_norm"]
            or not isfinite(v["max_norm"])
            or not 0 <= v["clip_rate"] <= 1
            or v["lr"] != job.lr(v["step"], 150)
            or any(
                not 0 < v[k]["loss"] < 100 or not 0 <= v[k]["accuracy"] <= 1
                for k in ("common", "native")
            )
        ):
            raise ValueError("Invalid training record")
    return r


def read(arm, seed):
    return validate(json.loads(path(arm, seed).read_text()), arm, seed)


def run(arm, seed, ids):
    out = path(arm, seed)
    ref, identity = reference(arm, seed)
    if job.board() != ref["board"] or (
        job.digest([ids.training]),
        job.digest([ids.validation]),
    ) != (ref["tokens"], ref["heldout"]):
        raise ValueError("Changed board or sample order")
    if out.exists():
        read(arm, seed)
        return
    print("START", arm, seed, flush=True)
    start = time.monotonic()
    with recipe(arm):
        r = job.train(CONFIG, "pre" if arm == "vo" else arm, seed, ids)
    r.update(
        worker=source(),
        control=identity,
        batch=16,
        arm=arm,
        elapsed=time.monotonic() - start,
    )
    validate(r, arm, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(r, f, allow_nan=False, indent=1)
    print("VERIFIED", arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--arms", choices=CASES, nargs="+", default=CASES)
    a = p.parse_args()
    study.tail_grid.setup()
    train.h.tail_margins.check(study.ROOT)
    with torch.cuda.stream(torch.cuda.Stream()), mixed.experiment():
        ids = data()
        for index, seed in enumerate(study.SEEDS[a.shard :: 2]):
            for arm in a.arms[:: 1 - 2 * (index ^ a.shard)]:
                run(arm, seed, ids)
