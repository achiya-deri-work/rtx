"""Test whether the early learning gap can be avoided by changing only LR warmup.

Run each trial in a dedicated worker. MXFP8 through update 300 and NVFP4
thereafter, for both directions of the hidden projections and SiTU. All
parameters, FP32 masters and optimizer state remain live across the boundary.
"""

import argparse
import json
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_margins
from . import tail_precision as study

job = study.job
ARM = "mx300"
WARM = 300


def source():
    return sha256(Path(__file__).read_bytes() + study.source().encode()).hexdigest()


def to_nv(model):
    original = list(model.named_parameters())
    for layer in model.layers:
        att = layer.self_attn
        for attr in ("qkv_proj", "out_proj"):
            old = getattr(att, attr)
            if type(old) is not study.layers.Projection or old.mode != "mx":
                raise ValueError("Expected full MXFP8")
            setattr(att, attr, job.tail.Linear(old, "nv"))
        if type(layer.mlp) is not study.layers.StackSiTU or layer.mlp.mode != "mx":
            raise ValueError("Expected MXFP8 SiTU")
        layer.mlp = job.tail.MLP(layer.mlp.source, "nv")
    if any(
        name != new or a is not b
        for (name, a), (new, b) in zip(original, model.named_parameters(), strict=True)
    ):
        raise ValueError("Logical parameter identity changed")


@torch.no_grad()
def score(model, ids):
    return (
        torch.stack([torch.stack(job.metrics(model, t)) for t in ids]).mean(0).tolist()
    )


@contextmanager
def policy(ids, boundary):
    model = opt = masters = None
    build = job.tail.build
    original = job.optimizer

    def create(*a, **kw):
        return study._configure(build(*a, **kw), "mx")

    def optimizer(m, params):
        nonlocal model, opt, masters
        model = m
        masters = params
        opt = original(m, params)
        return opt

    # The original trainer already separates warmup and full-step captures.
    # Only the held-out graphs span the change. Release those before recapture.
    graphs = []

    class Replay(job.replay.Replay):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            graphs.append(self)

        def __call__(self, t):
            if self.step.__name__ == "full" and not self.count:
                if (
                    len(graphs) != 4
                    or graphs[0].count != WARM
                    or any(v["step"].item() != WARM for v in opt.adam.state.values())
                ):
                    raise ValueError("Not at update 300")
                torch.cuda.synchronize()
                for runner in graphs:
                    if runner is not self:
                        runner.graph = None
                        runner.metrics = None
                        runner.count = 0
                before = job.digest(job.replay.state_tensors(model, masters, opt))
                rng = torch.cuda.get_rng_state()
                to_nv(model)
                model.eval()
                heldout = ids[study.CONFIG.steps :]
                boundary["native"] = score(model, heldout)
                study.common(model, True)
                boundary["common"] = score(model, heldout)
                study.common(model, False)
                model.train()
                if before != job.digest(
                    job.replay.state_tensors(model, masters, opt)
                ) or not torch.cuda.get_rng_state().equal(rng):
                    raise ValueError(
                        "The switch changed weights, optimizer or random stream"
                    )
                boundary["state"] = before
                boundary["step"] = WARM
                print("SWITCH", boundary, flush=True)
            return super().__call__(t)

    try:
        with (
            patch.dict(job.POLICIES, {ARM: job.P()}),
            patch.object(job.tail, "build", create),
            patch.object(job, "optimizer", optimizer),
            patch.object(job.tail, "common", study.common),
            patch.object(job.replay, "Replay", Replay),
        ):
            yield
    finally:
        graphs.clear()


def check(root, r, seed):
    base = study.read(root, "mx", seed)
    study.match(r, base)
    if (
        r["name"],
        r["worker"],
        r["source"],
        r["switch"]["step"],
        r["steps"],
        r["warm"],
    ) != (ARM, source(), job.source(), WARM, 3000, WARM):
        raise ValueError("Bad warmup recipe")
    if [row["step"] for row in r["records"]] != list(range(0, 3001, 100)):
        raise ValueError("Missing observations")
    for a, b in zip(r["records"][:4], base["records"][:4], strict=True):
        if any(a[k] != b[k] for k in a.keys() | b.keys() if k != "seconds"):
            raise ValueError(("Changed warmup", a["step"]))
    ref = base["records"][3]["common"]
    if (
        r["switch"]["common"] != [ref["loss"], ref["accuracy"]]
        or r["final"] == base["final"]
    ):
        raise ValueError("Switch verification failed")


def run(root, seed, ids):
    base = study.read(root, "mx", seed)
    if base["board"] != job.board():
        raise ValueError("Wrong GPU")
    dest = root / f"{ARM}-{seed}.json"
    if dest.exists():
        check(root, json.loads(dest.read_text()), seed)
        return
    boundary = {}
    start = time.monotonic()
    with policy(ids, boundary):
        r = job.train(study.CONFIG, ARM, seed, ids)
    r.update(worker=source(), switch=boundary, elapsed=time.monotonic() - start)
    check(root, r, seed)
    with dest.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--root", type=Path, default=study.ROOT)
    a = p.parse_args()
    tail_margins.check(a.root)
    study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for seed in study.SEEDS[a.shard :: 2]:
            run(a.root, seed, ids)
