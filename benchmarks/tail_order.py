"""Paired sequence permutations and a common MXFP8 readout on live D512 weights."""

import argparse
import gc
import json
import time
from copy import deepcopy
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import tail_horizon as h

batch, job, study = h.batch, h.job, h.study
ROOT = h.ROOT / "orders"
ARMS = ("mx", "vo", "pre")
ORDERS = dict(zip(study.SEEDS, (81271, 32081, 94009, 57251), strict=True))


def source():
    return sha256(Path(__file__).read_bytes() + h.source().encode()).hexdigest()


def permutation(seed):
    # Shuffle whole sequences inside budget boundaries so each final budget
    # sees the same multiset as before, including the extra training tokens.
    rng = np.random.default_rng(ORDERS[seed])
    cuts = [
        0,
        h.LIMIT,
        h.schedule("vo", seed)[h.LIMIT],
        h.schedule("pre", seed)[h.LIMIT],
        h.MAX,
    ]
    return np.concatenate(
        [rng.permutation(np.arange(a * 16, b * 16)) for a, b in pairwise(cuts)]
    )


def shuffled(train, seed):
    if train.shape != (h.MAX, 16, 513):
        raise ValueError("Unexpected token geometry")
    order = torch.as_tensor(permutation(seed), device=train.device)
    return train.view(-1, 513).index_select(0, order).view_as(train)


def path(arm, seed):
    return ROOT / f"{arm}-{seed}.json"


def identity(arm, seed):
    return {
        "arm": arm,
        "seed": seed,
        "order": ORDERS[seed],
        "source": source(),
        "original": sha256(h.path(arm, seed).read_bytes()).hexdigest(),
    }


def check_start(prefix, ref):
    for k in (
        "name",
        "seed",
        "init",
        "matrices",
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
        "rng",
    ):
        if prefix[k] != ref[k]:
            raise ValueError(("Prefix mismatch", k))
    if prefix["records"][0] != ref["records"][0] or any(
        prefix[k] == ref[k] for k in ("tokens", "final")
    ):
        raise ValueError("Invalid initial readout or inactive shuffle")


def read(arm, seed):
    r = json.loads(path(arm, seed).read_text())
    ref = h.read(arm, seed)
    check_start(r["training"], batch.read(arm, seed))
    if (
        any(r[k] != v for k, v in identity(arm, seed).items())
        or r["extra"] != ref["extra"]
        or r["board"] != ref["board"]
        or r["tokens"] == ref["tokens"]
    ):
        raise ValueError("Experiment identity mismatch")
    if [s["step"] for s in r["scores"]] != [s["step"] for s in ref["scores"]] or r[
        "scores"
    ][0]["state"] != r["training"]["final"]:
        raise ValueError("Incomplete validation")
    for s, control in zip(r["scores"], ref["scores"], strict=True):
        if s["rng"] != control["rng"] or s["state"] == control["state"]:
            raise ValueError("Rounding or trajectory mismatch")
        for label in ("native", "common", "mx"):
            if not (0 < s[label]["loss"] < 100 and 0 <= s[label]["accuracy"] <= 1):
                raise ValueError("Invalid validation")
        if arm == "mx" and s["native"] != s["mx"]:
            raise ValueError("MXFP8 readout mismatch")
    last = h.START
    for v in r["intervals"]:
        if (
            v["begin"] != last
            or not last < v["end"]
            or not (
                0 < v["seconds"]
                and 0 < v["norm"] <= v["max_norm"]
                and 0 <= v["clip"] <= 1
                and all(np.isfinite(list(v.values())))
            )
        ):
            raise ValueError("Invalid update interval")
        last = v["end"]
    if last != r["scores"][-1]["step"]:
        raise ValueError("Missing updates")
    return r


def mx_view(model):
    # Share live parameters, but keep the original graph's module modes independent.
    view = deepcopy(model, {id(p): p for p in model.parameters()})
    view = study._configure(view, "mx").eval()
    if any(
        x is not y for x, y in zip(model.parameters(), view.parameters(), strict=True)
    ):
        raise ValueError("MXFP8 readout copied parameters")
    return view


def run(arm, seed, tr, extra, held):
    out = path(arm, seed)
    if out.exists():
        read(arm, seed)
        return
    ref = batch.read(arm, seed)
    old = h.read(arm, seed)
    if (
        job.board() != ref["board"]
        or job.digest([extra]) != old["extra"]
        or job.digest([held]) != ref["heldout"]
    ):
        raise ValueError("Board or held-out split mismatch")
    stream = batch.Stream(torch.cat((tr[: h.START].view(-1, 8, 513), held)))
    graphs = {}
    states = []

    class Capture(batch.Replay):
        def __init__(self, step, *args, **kw):
            super().__init__(step, *args, **kw)
            graphs.setdefault(step.__name__, []).append(self)

    def optimizer(model, masters):
        opt = batch.train.h.heads(model, masters)
        states.extend((model, opt))
        return opt

    print("START", arm, seed, ORDERS[seed], flush=True)
    start = time.monotonic()
    with (
        batch.recipe(arm),
        patch.object(job, "optimizer", optimizer),
        patch.object(job.replay, "Replay", Capture),
    ):
        prefix = job.train(batch.CONFIG, ref["name"], seed, stream)
        check_start(prefix, ref)
        model, opt = states
        (step,) = graphs["full"]
        native, common = graphs["evaluate"]
        view = mx_view(model)
        mx = batch.Replay(lambda t: job.metrics(view, t), extra[0], warmup=2)
        result = {
            **identity(arm, seed),
            "training": prefix,
            "board": job.board(),
            "prefix_rng": prefix["rng"],
            "prefix": prefix["final"],
            "tokens": job.digest([tr[: h.LIMIT]]),
            "full_stream": job.digest([tr]),
            "extra": job.digest([extra]),
            "intervals": [],
            "scores": [],
        }

        @torch.no_grad()
        def evaluate(n):
            model.eval()
            rng = torch.cuda.get_rng_state()
            state = job.digest(model.parameters())
            row = {"step": n, "state": state, "rng": job.digest([rng])}
            for label, runner in (("native", native), ("common", common), ("mx", mx)):
                job.tail.common(model, label == "common")
                scores = torch.stack([torch.stack(runner(t)) for t in extra])
                expected = torch.stack(
                    job.metrics(view if label == "mx" else model, extra[-1])
                )
                if not torch.equal(scores[-1], expected) or not scores.isfinite().all():
                    raise ValueError(("Invalid readout", label))
                loss, accuracy = scores.mean(0).tolist()
                row[label] = {"loss": loss, "accuracy": accuracy}
            model.train()
            if not rng.equal(torch.cuda.get_rng_state()) or state != job.digest(
                model.parameters()
            ):
                raise ValueError("Readout changed training state")
            if arm == "mx" and row["native"] != row["mx"]:
                raise ValueError("MXFP8 reference mismatch")
            return row

        prev = h.START
        for control in old["scores"]:
            n = control["step"]
            if n > prev:
                torch.cuda.synchronize()
                begin = time.monotonic()
                x = torch.stack([torch.stack(step(t)) for t in tr[prev:n]])
                torch.cuda.synchronize()
                elapsed = time.monotonic() - begin
                if (
                    not x.isfinite().all()
                    or step.count + prefix["warm"] != n
                    or any(v["step"].item() != n for v in opt.adam.state.values())
                ):
                    raise ValueError("Invalid training")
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
            row = evaluate(n)
            if row["rng"] != control["rng"]:
                raise ValueError("Different stochastic stream")
            result["scores"].append(row)
            print(
                "CHECK",
                arm,
                seed,
                n,
                row["native"]["loss"],
                row["mx"]["loss"],
                flush=True,
            )
            prev = n
        result.update(
            peak=torch.cuda.max_memory_allocated(), seconds=time.monotonic() - start
        )
    with out.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)
    read(arm, seed)
    print("VERIFIED", arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    study.tail_grid.setup()
    batch.train.h.tail_margins.check(study.ROOT)
    with torch.cuda.stream(torch.cuda.Stream()), batch.mixed.experiment():
        tr, extra, held = h.data()
        for j, seed in enumerate(study.SEEDS[a.shard :: 2]):
            if job.digest([tr]) != h.read("mx", seed)["full_stream"]:
                raise ValueError("Training corpus changed")
            tokens = shuffled(tr, seed)
            for arm in ARMS[:: 1 - 2 * (a.shard ^ j)]:
                run(arm, seed, tokens, extra, held)
                gc.collect()
