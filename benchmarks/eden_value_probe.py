"""Separate V input and weight error and test multiplicative correction under Muon."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from rtx.experimental_eden_projection import _pack_pair, eden_projection

from . import eden_qkv_source as source
from . import train_eden_projection as train
from .eden_matrix import SEEDS, make_ids, parameters, recipe_id
from .run_eden_matrix import checked, match

ARMS = ("control", "x", "w", "xw")
STUDIES = ("restore", "gain")


def rms_gain(full, packed):
    # One scalar per input row or output channel. Preserve zeros.
    energy = packed.float().square().sum(-1)
    return torch.where(
        energy > 0,
        (full.float().square().sum(-1) / energy.clamp_min(1e-30)).sqrt(),
        1.0,
    )


def value(study, arm, x, w, native):
    if study == "gain" and arm == "control":
        return native
    if study == "restore" and arm == "xw":
        return linear(x, w)
    xp, sx, wp, sw, f = _pack_pair(
        x.flatten(0, -2), w, x.new_empty(0, dtype=torch.float32), True
    )
    a = source.decode(xp, sx, f[0]).view_as(x)
    b = source.decode(wp, sw, f[1])
    if study == "restore":
        return linear(x if "x" in arm else a, w if "w" in arm else b)
    y = native.float()
    if "x" in arm:
        y = y * rms_gain(x, a).unsqueeze(-1)
    if "w" in arm:
        y = y * rms_gain(w, b)
    return y.to(native.dtype)


class Value(source.QKV):
    def __init__(self, *args, study, intervention, **kwargs):
        super().__init__(*args, arm="native", **kwargs)
        self.intervention = intervention
        self.study = study

    def forward(self, x):
        if not self.is_qkv or self.mode == "bf16":
            return super().forward(x)
        x = x.contiguous()
        y = eden_projection(x, self.weight, packing="fixed", joint_dy=True, k128=True)
        q, k, v = y.detach().chunk(3, -1)
        w = self.weight.detach().chunk(3, 0)[2]
        v = value(self.study, self.intervention, x.detach(), w, v)
        return source._Local.apply(torch.cat((q, k, v), -1), y)


def identity():
    return hashlib.sha256(
        Path(__file__).read_bytes() + source.source_hash().encode()
    ).hexdigest()


def validate(r, study, arm, seed):
    checked(r, "dense32", "muon", "fixed", seed)
    if (r["recipe_id"], r["value_source"], r["value_study"], r["value_arm"]) != (
        recipe_id(),
        identity(),
        study,
        arm,
    ):
        raise ValueError("Changed value study")
    if r["optim_recipe"] != {
        "lr": 3e-4,
        "weight_decay": 0.1,
        "betas": [0.9, 0.95],
        "clip": 1.0,
        "muon": "logical_qkv_o_gate_up_down_ns5_nesterov_0.95_match_rms_adamw",
    }:
        raise ValueError("Changed optimizer")


def run(root, study, tokens):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    ids = make_ids(parameters(root, "dense32", "muon", "fixed"), tokens, False)
    cohort = []
    for arm in ARMS:
        out = root / study / arm
        out.mkdir(parents=True, exist_ok=True)
        args = parameters(out, "dense32", "muon", "fixed")
        args.output = out
        with patch.object(
            train,
            "Projection",
            lambda *a, arm=arm, **kw: Value(*a, study=study, intervention=arm, **kw),
        ):
            for seed in SEEDS:
                dest = out / f"fixed-{seed}.json"
                if dest.exists():
                    raise FileExistsError(dest)
                train.run(args, seed, ids)
                r = json.loads(dest.read_text())
                r.update(value_source=identity(), value_arm=arm, value_study=study)
                validate(r, study, arm, seed)
                cohort.append(r)
                match(cohort)
                dest.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
                print("DONE", study, arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("study", choices=STUDIES)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    run(a.out, a.study, a.tokens)
