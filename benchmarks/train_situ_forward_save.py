"""Matched 600-update MoE82 routed gate/up dW study with a common H128 schedule."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import eden_sparse
from . import situ_forward_save as axes
from . import train_eden_projection as train
from .compare_situ_forward_save import plans
from .eden_matrix import make_ids, parameters
from .run_eden_matrix import checked, match


def run(root, tokens, seeds, opt, modes):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    digest = hashlib.sha256(
        Path(__file__).read_bytes() + Path(axes.__file__).read_bytes()
    ).hexdigest()
    original = eden_sparse.situ_eden_routed_experts
    plan = plans(1)[3]
    records = []
    for i, seed in enumerate(seeds):
        k = i % len(modes)
        for mode in modes[k:] + modes[:k]:
            torch.compiler.reset()
            args = parameters(root / mode, "moe82", opt, "fixed")
            args.bank["plan"] = plan
            args.output.mkdir(parents=True, exist_ok=True)
            dest = args.output / f"fixed-{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            ids = make_ids(args, tokens, False)

            def forward(x, g, w, route, *, schedule, mode=mode, **kwargs):
                if mode == "original":
                    return original(x, g, w, route, schedule=schedule, **kwargs)
                if kwargs != {
                    "route_gradient": "hidden",
                    "rotation_size": 16,
                    "square_weights": True,
                    "fixed_weight_scale": False,
                }:
                    raise ValueError("Expected dynamic H128 schedule")
                return axes.study(x, g, w, route, schedule, "joined", True)

            with patch.object(eden_sparse, "situ_eden_routed_experts", forward):
                train.run(args, seed, ids)
            r = json.loads(dest.read_text())
            checked(r, "moe82", opt, "fixed", seed)
            r.update(gate_pack=mode, study_hash=digest)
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
        choices=["original", "joined6"],
        default=["original", "joined6"],
    )
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    run(a.root, a.tokens, a.seeds, a.opt, a.modes)
