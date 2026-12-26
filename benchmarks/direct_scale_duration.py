"""Long matched Muon comparison. Run both control shards, freeze, then both trials."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import stdev
from unittest.mock import patch

import torch

from . import direct_scale_probe as probe
from . import train_eden_projection as train
from .eden_matrix import MODELS, make_ids, parameters, recipe_id
from .run_eden_matrix import COUNTS, checked, match
from .train_direct_projection import NAME, PARAMS, SPEC, direct

STEPS = 3000
SEEDS = (711, 712, 713, 714)
POLICIES = ("mx", "base", "both")


def source():
    kernel = Path(direct.__file__).parent / "kernels"
    files = [Path(f) for f in (__file__, probe.__file__, direct.__file__)]
    files.extend(
        kernel / (name + ".py")
        for name in (
            "eden_direct",
            "eden_dual_gradient",
            "eden_projection",
            "pingpong",
            "nvfp4_gemm",
        )
    )
    h = hashlib.sha256(recipe_id().encode())
    for path in files:
        h.update(path.read_bytes())
    return h.hexdigest()


def arm(mode):
    return "mx" if mode == "mx" else "fixed"


def path(root, mode, seed):
    return root / mode / NAME / "muon" / f"{arm(mode)}-{seed}.json"


def load(root, mode, seed):
    r = json.loads(path(root, mode, seed).read_text())
    checked(r, NAME, "muon", arm(mode), seed, steps=STEPS, mlp_arm="fixed")
    if (
        r["strategy"] != mode
        or r["digest"] != source()
        or r["shard"] != SEEDS.index(seed) % 2
    ):
        raise ValueError("Unmatched arm, source or shard")
    return r


def controls(root, freeze=False):
    runs = [load(root, "mx", seed) for seed in SEEDS]
    match(runs)
    gate = {
        "digest": source(),
        "seeds": SEEDS,
        "train": runs[0]["train_hash"],
        "validation": runs[0]["validation_hash"],
        "controls": [r["records"][-1]["native"] for r in runs],
    }
    for key in ("loss", "accuracy"):
        gate[key] = stdev(x[key] for x in gate["controls"])
    out = root / "margins.json"
    if freeze:
        if any(path(root, m, s).exists() for m in POLICIES[1:] for s in SEEDS):
            raise ValueError("Freeze margins before the first candidate")
        with out.open("x") as f:
            json.dump(gate, f, indent=2, allow_nan=False)
            f.write("\n")
    if json.loads(out.read_text()) != json.loads(json.dumps(gate)):
        raise ValueError("Control margins changed")
    return runs, gate


def run(root, phase, shard, tokens):
    if phase == "freeze":
        print(controls(root, True)[1])
        return
    prior = [] if phase == "control" else controls(root)[0]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    digest = source()
    for j, seed in enumerate(SEEDS[shard::2]):
        modes = (
            ("mx",)
            if phase == "control"
            else (("base", "both") if j == 0 else ("both", "base"))
        )
        for mode in modes:
            dest = path(root, mode, seed)
            if not dest.exists():
                args = parameters(root / mode, NAME, "muon", arm(mode), steps=STEPS)
                args.mlp_precision = "fixed"
                args.output.mkdir(parents=True, exist_ok=True)
                ids = make_ids(args, tokens, False)
                torch.compiler.reset()
                print("START", seed, mode, flush=True)
                with patch.object(
                    train,
                    "eden_projection",
                    partial(probe.projection, mode=mode, reserve=False),
                ):
                    train.run(args, seed, ids)
                r = json.loads(dest.read_text())
                r.update(
                    strategy=mode,
                    digest=digest,
                    shard=shard,
                    board_hash=hashlib.sha256(
                        str(torch.cuda.get_device_properties(0).uuid).encode()
                    ).hexdigest(),
                )
                dest.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
            result = load(root, mode, seed)
            prior.append(result)
            match(prior)
            if len({r["board_hash"] for r in prior if r["seed"] == seed}) != 1:
                raise ValueError("Devices changed within seed")
            print("DONE", seed, mode, result["records"][-1]["native"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("control", "freeze", "trial"))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = parser.parse_args()
    if a.phase != "freeze" and a.shard is None:
        parser.error("Select a shard for training")
    with patch.dict(MODELS, {NAME: SPEC}), patch.dict(COUNTS, {NAME: (PARAMS, PARAMS)}):
        run(a.root, a.phase, a.shard, a.tokens)
