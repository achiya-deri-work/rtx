"""Replay frozen D512 controls and capture pre-update states for paired diagnostics."""

import argparse
import json
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import direct_scale_duration as study
from .train_dense_situ import digest, make_training_step

STEPS = (600, 2800)
TOKENS = Path("training_data/tinystories-train-00000.byte_tokens.npy")


@contextmanager
def recipe():
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with (
        patch.dict(study.MODELS, {study.NAME: study.SPEC}),
        patch.dict(study.COUNTS, {study.NAME: (study.PARAMS, study.PARAMS)}),
    ):
        yield


def parameters(root, mode, tokens):
    args = study.parameters(
        root / mode, study.NAME, "muon", study.arm(mode), steps=study.STEPS
    )
    args.mlp_precision = "fixed"
    return args, study.make_ids(args, tokens, False)


def board():
    return sha256(str(torch.cuda.get_device_properties(0).uuid).encode()).hexdigest()


def capture(out, mode, seed, args, ids):
    def setup(*a, **kw):
        factory = kw["optimizer_factory"]

        def build(model, masters):
            nonlocal opt, params
            opt = factory(model, masters)
            params = masters
            return opt

        kw["optimizer_factory"] = build
        opt = params = None
        step, model, forward, meta = make_training_step(*a, **kw)
        index = 0

        def save(t):
            nonlocal index
            result = step(t)
            index += 1
            if index in STEPS:
                weights = list(model.parameters())
                if not all(
                    torch.equal(p, q.bfloat16())
                    for p, q in zip(weights, params, strict=True)
                ):
                    raise ValueError("Master copy mismatch")
                record = {
                    "arm": mode,
                    "seed": seed,
                    "step": index,
                    "source": study.source(),
                    "board": board(),
                    "names": [n for n, _ in model.named_parameters()],
                    "init_hash": meta["init_hash"],
                    "tokens_hash": meta["tokens_hash"],
                    "bf16_hash": digest(weights),
                    "master_hash": digest(params),
                    "masters": [p.detach() for p in params],
                    "muon": opt.muon.state_dict(),
                    "adam": opt.adam.state_dict(),
                    "rng": torch.cuda.get_rng_state(),
                }
                with (out / f"{mode}-{seed}-{index}.pt").open("xb") as f:
                    torch.save(record, f)
                print("SAVED", mode, seed, index, record["bf16_hash"], flush=True)
            return result

        return save, model, forward, meta

    torch.compiler.reset()
    with (
        patch.object(study.train, "make_training_step", setup),
        patch.object(
            study.train,
            "eden_projection",
            partial(study.probe.projection, mode=mode, reserve=False),
        ),
    ):
        study.train.run(args, seed, ids)


def replay(out, history, mode, seed, tokens):
    ref = study.load(history, mode, seed)
    if ref["board_hash"] != board():
        raise ValueError("Different GPU")
    args, ids = parameters(out, mode, tokens)
    if digest([ids]) != ref["tokens_hash"]:
        raise ValueError("Different training stream")
    path = study.path(out, mode, seed)
    if path.exists():
        raise FileExistsError(path)
    args.output.mkdir(parents=True, exist_ok=True)
    capture(out, mode, seed, args, ids)
    run = json.loads(path.read_text())
    study.checked(
        run,
        study.NAME,
        "muon",
        study.arm(mode),
        seed,
        steps=study.STEPS,
        mlp_arm="fixed",
    )
    study.match([ref, run])
    if ref["optim_recipe"] != run["optim_recipe"]:
        raise ValueError("Optimizer mismatch")
    changed = [
        (a["step"], k)
        for a, b in zip(ref["records"], run["records"], strict=True)
        for k in sorted(a.keys() | b.keys())
        if k not in ("tokens_per_second", "peak_allocated") and a.get(k) != b.get(k)
    ]
    proof = {
        "seed": seed,
        "arm": mode,
        "steps": STEPS,
        "board": board(),
        "recipe": study.source(),
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
        "init": ref["init_hash"],
        "stream": ref["tokens_hash"],
        "changed": changed,
        "checks": len(run["records"]),
    }
    with (out / f"{mode}-{seed}.json").open("x") as f:
        json.dump(proof, f, indent=2)
    print("CHECK", mode, seed, len(changed), changed[:6], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("--seed", required=True, type=int, choices=study.SEEDS)
    p.add_argument("--tokens", type=Path, default=TOKENS)
    a = p.parse_args()
    with recipe():
        for mode in ("base", "mx") if a.seed % 2 else ("mx", "base"):
            replay(a.out, a.history, mode, a.seed, a.tokens)
