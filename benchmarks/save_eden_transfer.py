"""Retain BF16 evaluation checkpoints from the existing 600-update training matrix."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import eden_matrix as matrix
from . import run_eden_matrix as checks
from . import train_eden_projection as train
from .save_projection_states import TOKENS, board
from .train_dense_situ import digest, make_training_step

OUT = Path("docs/nvfp4_goal/trained_inference/transfer")
NAMES = ("dense1024", "moe82")
SEEDS = (711, 712, 713)
OPTS = ("muon", "adamw")


def archive(name, opt, seed):
    p = checks.record_path(OUT.parents[1] / "matrix", name, opt, "fixed", seed)
    return json.loads(p.read_text())


def source():
    return sha256(Path(__file__).read_bytes() + matrix.recipe_id().encode()).hexdigest()


def validate(log, name, opt, seed):
    checks.checked(log, name, opt, "fixed", seed)
    old = archive(name, opt, seed)
    for k in (
        "init_hash",
        "tokens_hash",
        "validation_hash",
        "train_hash",
        "optim_recipe",
        "params",
        "batch",
        "seq",
        "torch",
        "device",
    ):
        if log[k] != old[k]:
            raise ValueError(("Recipe mismatch", k))
    if log["recipe_id"] != matrix.recipe_id():
        raise ValueError("Changed trainer")
    return old


def record_path(out, name, opt, seed):
    return matrix.path(out / "train", name, opt, "fixed", seed)


def key(name, opt, seed):
    return f"{name}-{opt}-{seed}"


def save(out, storage, name, opt, seed):
    path = record_path(out, name, opt, seed)
    label = key(name, opt, seed)
    dest = storage / f"{label}.pt"
    if dest.exists() or path.exists():
        raise FileExistsError(label)
    args = matrix.parameters(out / "train", name, opt, "fixed")
    args.output.mkdir(exist_ok=True, parents=True)
    ids = matrix.make_ids(args, TOKENS, False)

    def setup(*a, **kw):
        nonlocal model
        result = make_training_step(*a, **kw)
        model = result[1]
        orig = archive(name, opt, seed)
        for k in ("init_hash", "tokens_hash", "validation_hash", "train_hash"):
            if result[-1][k] != orig[k]:
                raise ValueError(k)
        return result

    model = None
    torch.compiler.reset()
    with patch.object(train, "make_training_step", setup):
        train.run(args, seed, ids)
    log = json.loads(path.read_text())
    old = validate(log, name, opt, seed)
    state = {k: t.detach().cpu() for k, t in model.state_dict().items()}
    meta = {
        "key": label,
        "board": board(),
        "source": source(),
        "hash": digest(state.values()),
        "log": sha256(path.read_bytes()).hexdigest(),
        "matched_validation": sum(
            a["native"] == b["native"] and a["common"] == b["common"]
            for a, b in zip(old["records"], log["records"], strict=True)
        ),
    }
    torch.save({"state": state, "meta": meta}, dest)
    with (path.parent / f"{label}.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print(
        "SAVED",
        label,
        meta["matched_validation"],
        log["records"][-1]["native"],
        flush=True,
    )


def restore(out, storage, name, opt, seed):
    path = record_path(out, name, opt, seed)
    label = key(name, opt, seed)
    log = json.loads(path.read_text())
    validate(log, name, opt, seed)
    blob = torch.load(storage / f"{label}.pt", map_location="cpu", weights_only=True)
    meta = json.loads((path.parent / f"{label}.json").read_text())
    if (
        meta != blob["meta"]
        or meta["hash"] != digest(blob["state"].values())
        or meta["board"] != board()
        or meta["source"] != source()
        or meta["log"] != sha256(path.read_bytes()).hexdigest()
        or meta["key"] != label
    ):
        raise ValueError("Unverified checkpoint")
    args = matrix.parameters(out / "train", name, opt, "fixed")
    ids = matrix.make_ids(args, TOKENS, False)

    class Built(Exception):
        pass

    def setup(*a, **kw):
        nonlocal model
        _, model, _, init = make_training_step(*a, **kw)
        if any(
            init[k] != log[k]
            for k in ("init_hash", "tokens_hash", "validation_hash", "train_hash")
        ):
            raise ValueError("Changed inputs")
        raise Built

    model = None
    with patch.object(train, "make_training_step", setup):
        try:
            train.run(args, seed, ids)
        except Built:
            pass
    model.load_state_dict(blob["state"], strict=True)
    if digest(model.state_dict().values()) != meta["hash"]:
        raise ValueError("Changed visible weights")
    return model.eval(), ids, log, meta


def cases(shard):
    for seed in SEEDS:
        for name in NAMES:
            if (SEEDS.index(seed) + NAMES.index(name)) % 2 == shard:
                for opt in OPTS if seed % 2 else OPTS[::-1]:
                    yield name, opt, seed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("storage", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    a.storage.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for case in cases(a.shard):
        save(a.out, a.storage, *case)
