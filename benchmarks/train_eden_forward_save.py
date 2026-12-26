"""Matched 600-update Dense32 projection intervention, with NVFP4 SiTU unchanged."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import eden_forward_save as axes
from . import train_eden_projection as train
from .eden_matrix import make_ids, parameters
from .run_eden_matrix import checked, match


def run(root, tokens, seeds, opt, modes):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    digest = hashlib.sha256(
        Path(__file__).read_bytes() + Path(axes.__file__).read_bytes()
    ).hexdigest()
    original = train.eden_projection
    records = []
    for i, seed in enumerate(seeds):
        k = i % len(modes)
        for mode in modes[k:] + modes[:k]:
            torch.compiler.reset()
            args = parameters(root / mode, "dense32", opt, "fixed")
            args.output.mkdir(parents=True, exist_ok=True)
            dest = args.output / f"fixed-{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            ids = make_ids(args, tokens, False)

            def forward(x, w, mode=mode, **kwargs):
                if mode == "original":
                    return original(x, w, **kwargs)
                return axes.project(
                    x,
                    w,
                    rotate=mode == "rht",
                    extra=mode == "third",
                    k128=kwargs["k128"],
                    dw_tile=kwargs["dw_tile"],
                )

            with patch.object(train, "eden_projection", forward):
                train.run(args, seed, ids)
            r = json.loads(dest.read_text())
            checked(r, "dense32", opt, "fixed", seed)
            r.update(axes=mode, study_hash=digest)
            records.append(r)
            match(records)
            if r["optim_recipe"] != records[0]["optim_recipe"]:
                raise ValueError("Optimizer mismatch")
            dest.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
            print("DONE", seed, mode, r["records"][-1]["native"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=["muon", "adamw"])
    p.add_argument("--seeds", nargs="+", type=int, default=[711, 712, 713])
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["original", "direct", "third", "rht"],
        default=["original", "direct", "third"],
    )
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    run(a.root, a.tokens, a.seeds, a.opt, a.modes)
