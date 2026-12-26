"""Extend the verified B16 trajectory and evaluate at equal tokens and projected time."""

import argparse
import csv
import gc
import json
import time
from hashlib import sha256
from math import isfinite
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import tail_batch_study as batch

study, job = batch.study, batch.job
ROOT = batch.DEST / "horizon"
TIMINGS = batch.DEST / "timings.csv"
START, LIMIT, MAX = 1500, 4500, 4900
# Independently measure the last five windows in each budget without interpolating.
POINTS = (START, 2250, 3000, 3750, *range(4300, LIMIT + 1, 50))


def source():
    return sha256(
        Path(__file__).read_bytes() + batch.source().encode() + TIMINGS.read_bytes()
    ).hexdigest()


def schedule(arm, seed):
    if arm not in batch.CASES or seed not in study.SEEDS:
        raise ValueError("Unknown recipe or seed")
    if arm == "mx":
        return {n: n for n in POINTS}
    with TIMINGS.open() as f:
        (row,) = [
            r
            for r in csv.DictReader(f)
            if r["pair"] == arm and int(r["seed"]) == 713 + (seed - 713) % 2
        ]
    speed = float(row["speed"])
    if not 1 < speed <= MAX / LIMIT:
        raise ValueError("Timing outside the study budget")
    return {n: round(speed * n) for n in POINTS}


def split(data):
    width = 8 * 513
    if data.ndim != 1 or len(data) < (2 * MAX + 144) * width:
        raise ValueError("Training and evaluation splits overlap")
    return (
        data[: 2 * MAX * width].reshape(MAX, 16, 513),
        data[-144 * width : -16 * width].reshape(128, 8, 513),
        data[-16 * width :].reshape(16, 8, 513),
    )


def data():
    return tuple(
        torch.as_tensor(x.astype(np.int64), device="cuda")
        for x in split(np.load(job.TOKENS, mmap_mode="r"))
    )


def path(arm, seed):
    return ROOT / f"{arm}-{seed}.json"


def clean(row):
    return {k: v for k, v in row.items() if k != "seconds"}


def check_prefix(new, ref):
    for k in (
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
        "warm",
        "steps",
        "final",
        "rng",
    ):
        if new[k] != ref[k]:
            raise ValueError(("Changed 1500-step control", k))
    if list(map(clean, new["records"])) != list(map(clean, ref["records"])):
        raise ValueError("Changed control history")


def validate(r, arm, seed):
    ref = batch.read(arm, seed)
    sched = schedule(arm, seed)
    if (
        r["arm"],
        r["seed"],
        r["source"],
        r["board"],
        r["prefix"],
        r["prefix_rng"],
        r["control"],
    ) != (
        arm,
        seed,
        source(),
        ref["board"],
        ref["final"],
        ref["rng"],
        sha256(batch.path(arm, seed).read_bytes()).hexdigest(),
    ):
        raise ValueError("Unmatched prefix")
    checks = sorted(set(POINTS) | set(sched.values()))
    if [v["step"] for v in r["scores"]] != checks or r["scores"][0]["state"] != ref[
        "final"
    ]:
        raise ValueError("Missing validation checkpoint")
    if len({v["state"] for v in r["scores"]}) != len(checks):
        raise ValueError("Parameters failed to update")
    if [v["step"] for v in r["records"]] != list(range(START + 50, LIMIT + 1, 50)):
        raise ValueError("Incomplete training")
    for v in r["scores"] + r["records"]:
        if any(
            not 0 < v[k]["loss"] < 100 or not 0 <= v[k]["accuracy"] <= 1
            for k in ("native", "common")
        ):
            raise ValueError("Invalid validation")
    last = START
    for v in r["intervals"]:
        if not (
            v["begin"] == last
            and last < v["end"]
            and v["seconds"] > 0
            and 0 < v["norm"] <= v["max_norm"]
            and 0 <= v["clip"] <= 1
            and all(map(isfinite, v.values()))
        ):
            raise ValueError("Invalid training interval")
        last = v["end"]
    if last != checks[-1]:
        raise ValueError("Incomplete extension")
    return r


def read(arm, seed):
    return validate(json.loads(path(arm, seed).read_text()), arm, seed)


def run(arm, seed, ids):
    out = path(arm, seed)
    if out.exists():
        read(arm, seed)
        return
    tr, extra, held = ids
    ref = batch.read(arm, seed)
    if (job.board(), job.digest([tr[:START]]), job.digest([held])) != (
        ref["board"],
        ref["tokens"],
        ref["heldout"],
    ):
        raise ValueError("Board or data mismatch")
    stream = batch.Stream(torch.cat((tr[:START].view(-1, 8, 513), held)))
    state = []
    graphs = {}

    def optimizer(model, masters):
        opt = batch.train.h.heads(model, masters)
        state.extend([model, opt])
        return opt

    class Capture(batch.Replay):
        def __init__(self, step, *args, **kw):
            super().__init__(step, *args, **kw)
            graphs.setdefault(step.__name__, []).append(self)

    print("START", arm, seed, flush=True)
    start = time.monotonic()
    with (
        batch.recipe(arm),
        patch.object(job, "optimizer", optimizer),
        patch.object(job.replay, "Replay", Capture),
    ):
        prefix = job.train(batch.CONFIG, ref["name"], seed, stream)
        check_prefix(prefix, ref)
        print("EXACT", arm, seed, START, flush=True)
        model, opt = state
        (runner,) = graphs["full"]
        validators = graphs["evaluate"]
        if len(validators) != 2 or any(v.graph is None for v in [runner, *validators]):
            raise ValueError("Uncaptured training or evaluation")
        checks = set(POINTS) | set(schedule(arm, seed).values())
        result = {
            "source": source(),
            "control": sha256(batch.path(arm, seed).read_bytes()).hexdigest(),
            "board": job.board(),
            "seed": seed,
            "arm": arm,
            "prefix": prefix["final"],
            "prefix_rng": prefix["rng"],
            "tokens": job.digest([tr[:LIMIT]]),
            "full_stream": job.digest([tr]),
            "extra": job.digest([extra]),
            "scores": [],
            "records": [],
            "intervals": [],
            "prefix_seconds": time.monotonic() - start,
        }

        @torch.no_grad()
        def score(n, inputs, verify):
            row = {"step": n}
            rng = torch.cuda.get_rng_state()
            model.eval()
            for label, graph in zip(("native", "common"), validators, strict=True):
                job.tail.common(model, label == "common")
                scores = torch.stack([torch.stack(graph(t)) for t in inputs])
                if verify and not torch.stack(job.metrics(model, inputs[-1])).equal(
                    scores[-1]
                ):
                    raise ValueError("Stale readout")
                loss, acc = scores.mean(0).tolist()
                row[label] = {"loss": loss, "accuracy": acc}
            job.tail.common(model, False)
            model.train()
            if not rng.equal(torch.cuda.get_rng_state()):
                raise ValueError("Evaluation consumed entropy")
            if verify:
                row.update(state=job.digest(model.parameters()), rng=job.digest([rng]))
            return row

        prev = START
        for n in sorted(checks | set(range(START + 50, LIMIT + 1, 50))):
            if n > prev:
                torch.cuda.synchronize()
                begin = time.monotonic()
                x = torch.stack([torch.stack(runner(t)) for t in tr[prev:n]])
                torch.cuda.synchronize()
                elapsed = time.monotonic() - begin
                if (
                    not x.isfinite().all()
                    or runner.count + ref["warm"] != n
                    or any(v["step"].item() != n for v in opt.adam.state.values())
                ):
                    raise ValueError("Invalid trajectory")
                result["intervals"].append(
                    {
                        "begin": prev,
                        "end": n,
                        "seconds": elapsed,
                        "loss": x[:, 0].mean().item(),
                        "acc": x[:, 1].mean().item(),
                        "norm": x[:, 2].mean().item(),
                        "max_norm": x[:, 2].max().item(),
                        "clip": (x[:, 2] > 1).float().mean().item(),
                    }
                )
            if n <= LIMIT and n > START and n % 50 == 0:
                result["records"].append(score(n, held, False))
            if n in checks:
                rec = score(n, extra, True)
                result["scores"].append(rec)
                print("CHECK", arm, seed, n, rec["native"], flush=True)
            prev = n
        result.update(
            peak=torch.cuda.max_memory_allocated(), seconds=time.monotonic() - start
        )
    validate(result, arm, seed)
    with out.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)
    print("VERIFIED", arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--arms", nargs="+", choices=batch.CASES, default=batch.CASES)
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    study.tail_grid.setup()
    batch.train.h.tail_margins.check(study.ROOT)
    with torch.cuda.stream(torch.cuda.Stream()), batch.mixed.experiment():
        ids = data()
        for j, seed in enumerate(study.SEEDS[args.shard :: 2]):
            for arm in args.arms[:: 1 - 2 * (args.shard ^ j)]:
                run(arm, seed, ids)
                gc.collect()
