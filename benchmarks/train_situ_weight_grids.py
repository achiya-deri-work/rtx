"""Add a 6/6.75 weight arm to a matched MoE82 gate preparation cohort."""

import argparse
import hashlib
import json
from pathlib import Path

from . import situ_weight_grids
from .run_eden_matrix import checked, match
from .train_situ_forward_save import run


def add(root, tokens, opt):
    controls = []
    seeds = (711, 712, 713)
    for seed in seeds:
        src = root / "joined6" / "moe82" / opt / f"fixed-{seed}.json"
        controls.append(
            checked(json.loads(src.read_text()), "moe82", opt, "fixed", seed)
        )
    match(controls)
    with situ_weight_grids.use_grid("clip"):
        run(root / "clip", tokens, seeds, opt, ["joined6"])
    for seed, control in zip(seeds, controls, strict=True):
        loc = root / "clip" / "joined6" / "moe82" / opt / f"fixed-{seed}.json"
        cand = json.loads(loc.read_text())
        match([control, cand])
        if any(
            cand[k] != control[k] for k in ("study_hash", "optim_recipe", "recipe_id")
        ):
            raise ValueError("Incompatible controls")
        if cand["records"][0]["native"] == control["records"][0]["native"]:
            raise ValueError("Missing weight change")
        cand["weight_fit"] = [6.0, 6.75]
        cand["grid_hash"] = hashlib.sha256(
            Path(situ_weight_grids.__file__).read_bytes() + Path(__file__).read_bytes()
        ).hexdigest()
        loc.write_text(json.dumps(cand, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=["muon", "adamw"])
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    add(a.root, a.tokens, a.opt)
