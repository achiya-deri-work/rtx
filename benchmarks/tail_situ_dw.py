"""Validate the SiTU dW signal from matched one-step probes over real training."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_loss_products as edges

s = edges.states
study, h, job = s.study, s.h, s.job
DEST = study.ROOT / "situ_dw"


def source():
    return sha256(
        Path(__file__).read_bytes()
        + Path(edges.__file__).read_bytes()
        + s.source().encode()
    ).hexdigest()


def validate(r, ref):
    study.match(r, ref)
    for field in ("source", "rng", "name"):
        if r[field] != ref[field]:
            raise ValueError(("Changed training control", field))
    if (r["worker"], r["records"][0]) != (source(), ref["records"][0]):
        raise ValueError("Unexpected source or initial scores")
    if r["final"] in (ref["init"], ref["final"]) or [
        v["step"] for v in r["records"]
    ] != list(range(0, 3001, 100)):
        raise ValueError("Missing or inactive dW intervention")


def train(seed, ids):
    ref = s.first.policy.control(study.ROOT, "pre", seed)
    if job.board() != ref["board"]:
        raise ValueError("Use the matched GPU")
    dest = DEST / f"{seed}.json"
    if dest.exists():
        validate(json.loads(dest.read_text()), ref)
        return

    def forward(mod, x):
        if mod.mode == "bf16" or not torch.is_grad_enabled():
            return native(mod, x)
        if mod.precision != "nv" or mod.mode != "fixed":
            raise ValueError("Unexpected SiTU policy")
        return edges.situ(mod, "dw", x)

    native = job.tail.MLP.forward
    start = time.monotonic()
    with (
        study.recipe(),
        patch.object(job, "optimizer", h.heads),
        patch.object(job.tail.MLP, "forward", forward),
    ):
        r = job.train(study.CONFIG, "pre", seed, ids)
    r.update(worker=source(), elapsed=time.monotonic() - start)
    validate(r, ref)
    with dest.open("x") as f:
        f.write(json.dumps(r, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    study.tail_grid.setup()
    h.tail_margins.check(study.ROOT)
    DEST.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for seed in study.SEEDS[args.shard :: 2]:
            train(seed, ids)
