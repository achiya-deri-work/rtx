"""Fivefold token budget for matched MXFP8 and NVFP4 learning studies."""

import argparse
import hashlib
import json
from pathlib import Path

from .eden_matrix import (
    OPTIMIZERS,
    SEEDS,
    make_ids,
    parameters,
    path,
    recipe_id,
)
from .run_eden_matrix import checked, margins, match

STEPS = 3000
MODELS = ("dense32", "moe82")
ARMS = ("mx", "fixed")


def fingerprint():
    return hashlib.sha256(
        Path(__file__).read_bytes() + recipe_id().encode()
    ).hexdigest()


def validate(record, name, opt, arm, seed):
    checked(record, name, opt, arm, seed, steps=STEPS)
    if record["duration_driver"] != fingerprint():
        raise ValueError("Driver or recipe changed")


def load(root, name, opt, arm, seed):
    record = json.loads(path(root, name, opt, arm, seed).read_text())
    validate(record, name, opt, arm, seed)
    return record


def run(root, name, opt, tokens):
    import torch

    from .train_eden_projection import run as train

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    identity = fingerprint()
    ids = make_ids(parameters(root, name, opt, "mx", steps=STEPS), tokens, False)
    prior = []
    gate = root / name / opt / "margins.json"
    for arm in ARMS:
        args = parameters(root, name, opt, arm, steps=STEPS)
        args.output.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            dest = path(root, name, opt, arm, seed)
            if not dest.exists():
                if identity != fingerprint():
                    raise ValueError("Training sources changed")
                print("START", name, opt, arm, seed, flush=True)
                train(args, seed, ids)
                record = json.loads(dest.read_text())
                record.update(duration_driver=identity)
                validate(record, name, opt, arm, seed)
                match([*prior, record])
                tmp = dest.with_suffix(".verified")
                tmp.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
                tmp.replace(dest)
            prior.append(load(root, name, opt, arm, seed))
            match(prior)
            print("VERIFIED", name, opt, arm, seed, flush=True)
        if arm == "mx":
            threshold = margins(prior)
            if gate.exists():
                if json.loads(gate.read_text()) != threshold:
                    raise ValueError("Control margins changed")
            else:
                if any(path(root, name, opt, "fixed", s).exists() for s in SEEDS):
                    raise ValueError("Missing preregistered control margins")
                gate.write_text(json.dumps(threshold, indent=1, allow_nan=False) + "\n")
            print("MARGINS", threshold["loss"], threshold["accuracy_pp"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("name", choices=MODELS)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    args = p.parse_args()
    run(args.out, args.name, args.opt, args.tokens)
