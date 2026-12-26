"""Confirm the most accurate qualifying QKV pack from the speed screen."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from . import eden_neighbor
from . import train_eden_projection as train
from .eden_matrix import make_ids, parameters
from .run_eden_matrix import checked, match


def select(screen):
    rows = screen["rows"]
    if [r["mode"] for r in rows] != ["original", *eden_neighbor.ARMS]:
        raise ValueError("Incomplete QKV screen")
    feasible = [
        r
        for r in rows[1:]
        if r["passing"] == [4, 4]
        and r["cosine_error"][0][1] < rows[0]["cosine_error"][0][1]
    ]
    if not feasible:
        raise ValueError("No qualifying candidate")
    return min(feasible, key=lambda r: r["cosine_error"][0][1])["mode"]


def run(root, screen, tokens, seeds):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    best = select(json.loads(screen.read_text()))
    digest = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(eden_neighbor.__file__).read_bytes()
        + screen.read_bytes()
    ).hexdigest()
    print("SELECT", best, digest, flush=True)
    # Alternate which policy trains first. Separate graph caches and reset
    # initialization through the original driver at the start of every run.
    records = []
    for seed in seeds:
        for arm in ("original", best) if seed % 2 else (best, "original"):
            torch.compiler.reset()
            args = parameters(root / arm, "dense32", "muon", "fixed")
            args.output.mkdir(parents=True, exist_ok=True)
            ids = make_ids(args, tokens, False)
            dest = args.output / f"fixed-{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            with eden_neighbor.intervention(arm) if arm == best else nullcontext():
                train.run(args, seed, ids)
            r = json.loads(dest.read_text())
            checked(r, "dense32", "muon", "fixed", seed)
            r.update(qkv_encoder=arm, study_hash=digest)
            records.append(r)
            match(records)
            if r["optim_recipe"] != records[0]["optim_recipe"]:
                raise ValueError("Changed optimizer")
            if (
                len(records) % 2 == 0
                and r["records"][0]["native"] == records[-2]["records"][0]["native"]
            ):
                raise ValueError("Expected a change at initialization")
            dest.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
            print("DONE", arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("screen", type=Path)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(711, 717)))
    a = p.parse_args()
    run(a.root, a.screen, a.tokens, a.seeds)
