"""H128 normalized input trial at D512 with the same projection and shared experts."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_situ_moe as moe
from rtx.experimental_mxfp8_glu import saved_situ_experts

from . import eden_sparse, situ_one_pass
from . import train_eden_projection as train
from .compare_situ_one_pass import config
from .eden_matrix import MODELS, SEEDS, STEPS, Model, make_ids, parameters
from .run_eden_matrix import COUNTS, checked, match

NAME = "moe49"
SPEC = Model(512, 6, 8, 16, 1280, 32, 128, 512)
SIZES = (49_112_844, 16_082_700)
MODES = ("dynamic", "fused", "mx_bank")


def run(a):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    _, _, mx_plan, row = config(0)
    plan = asdict(moe.SiTUExpertSchedule(**row["nv"]))
    digest = hashlib.sha256(
        Path(__file__).read_bytes() + Path(situ_one_pass.__file__).read_bytes()
    ).hexdigest()
    current = eden_sparse.SparseSiTU.forward

    def mx(x, g, w, route, **kw):
        return saved_situ_experts(x, g, w, route, config=mx_plan)

    records = []
    for seed in a.seeds:
        shift = (seed - 711) % len(MODES)
        for mode in MODES[shift:] + MODES[:shift]:
            args = parameters(a.root / mode, NAME, a.opt, "mx", steps=a.steps)
            args.bank["plan"] = plan
            args.mlp_precision = "fixed"
            args.probe_expert_ranges = True
            dest = args.output / f"mx-{seed}.json"
            if not a.report and not dest.exists():
                ids = make_ids(args, a.tokens, False)
                torch.compiler.reset()
                args.output.mkdir(parents=True, exist_ok=True)
                probe = []

                def measured(self, x, probe=probe):
                    if not self.training and self.mode == "fixed":
                        z = x.abs()
                        probe.append(
                            torch.stack(
                                [z.amax().double(), (z > 14).sum(), (z > 21).sum()]
                            )
                        )
                    return current(self, x)

                policy = nullcontext()
                if mode == "fused":
                    policy = patch.object(
                        moe,
                        "_overlap_square",
                        partial(situ_one_pass.replace_pack, order="mixed", stream=True),
                    )
                elif mode == "mx_bank":
                    policy = patch.object(eden_sparse, "situ_eden_routed_experts", mx)
                with policy, patch.object(eden_sparse.SparseSiTU, "forward", measured):
                    train.run(args, seed, ids)
                r = json.loads(dest.read_text())
                ranges = torch.stack(probe).view(len(r["records"]), 16 * SPEC.depth, 3)
                for checkpoint, v in zip(r["records"], ranges, strict=True):
                    checkpoint["expert_x"] = {
                        "amax": float(v[:, 0].max()),
                        "above4": int(v[:, 1].sum()),
                        "above6": int(v[:, 2].sum()),
                    }
                r.update(
                    routed_policy=mode,
                    study_hash=digest,
                    routed_mx_plan=row["mx"],
                    board=hashlib.sha256(
                        str(torch.cuda.get_device_properties(0).uuid).encode()
                    ).hexdigest(),
                )
                dest.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
            r = json.loads(dest.read_text())
            checked(r, NAME, a.opt, "mx", seed, steps=a.steps, mlp_arm="fixed")
            valid_hashes = {digest}
            if mode == "dynamic" and seed == 711 and a.steps == 600:
                # First controls used the identical plan with wide_down omitted.
                # Only their post-run comparison missed its default False value.
                valid_hashes.add(
                    "bd70481b140466a7b23ddf9ae91ac14dfa68d46fd9c57f046d15879a947b40e7"
                )
            if (
                r["routed_policy"] != mode
                or r["study_hash"] not in valid_hashes
                or r["routed_mx_plan"] != row["mx"]
                or r["experts"]["nv_schedule"] != plan
            ):
                raise ValueError("Different routed study")
            records.append(r)
            match(records)
            if (
                r["optim_recipe"] != records[0]["optim_recipe"]
                or r["board"] != records[0]["board"]
            ):
                raise ValueError("Different optimizer or GPU")
            print("CHECKED", mode, seed, r["records"][-1]["native"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    with patch.dict(MODELS, {NAME: SPEC}), patch.dict(COUNTS, {NAME: SIZES}):
        run(a)
