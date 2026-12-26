"""Locate forward sensitivity, holding the local NVFP4 VJPs fixed."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from . import eden_forward_cross as cross
from . import eden_gradient_split as split
from . import train_eden_projection as train
from .eden_matrix import SEEDS, make_ids, parameters, recipe_id
from .report_eden_matrix import write
from .run_eden_matrix import checked, match

SCOPES = ("none", "qkv", "o", "situ", "all")
ROLES = ("qkv", "o", "situ")


def assignment(scope):
    if scope not in SCOPES:
        raise ValueError("Unknown forward intervention")
    return {k: ("mx" if scope in ("all", k) else "fixed") for k in ROLES}


class _Readout:
    # The training driver switches all modules to BF16 for the common
    # readout and restores its baseline mode afterwards.
    @property
    def mode(self):
        return self._readout_mode

    @mode.setter
    def mode(self, value):
        if value not in ("bf16", "mx", "fixed"):
            raise ValueError("Unexpected mode")
        self._readout_mode = "bf16" if value == "bf16" else "mx"


@contextmanager
def scoped(scope):
    roles = assignment(scope)
    native = train.Projection
    with cross.intervention("mx-nv"):

        class SwitchedProjection(_Readout, train.Projection):
            pass

        class SwitchedSiTU(_Readout, train.StackSiTU):
            pass

    def make(layer, *args, **kwargs):
        n, d = layer.weight.shape
        if n not in (d, 3 * d):
            raise ValueError("Expected MHA projection")
        role = "o" if n == d else "qkv"
        cls = SwitchedProjection if roles[role] == "mx" else native
        return cls(layer, *args, **kwargs)

    mlp = SwitchedSiTU if roles["situ"] == "mx" else train.StackSiTU
    with patch.multiple(train, Projection=make, StackSiTU=mlp):
        yield


def source_hash():
    return hashlib.sha256(
        b"".join(
            Path(p).read_bytes() for p in (__file__, cross.__file__, split.__file__)
        )
    ).hexdigest()


def report(root):
    rows = []
    records = []
    sources = (recipe_id(), source_hash())
    for seed in SEEDS:
        for scope in SCOPES:
            p = root / scope / "dense32" / "muon" / f"fixed-{seed}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            if "forward_override" not in r:
                continue
            if (
                (r["recipe_id"], r["intervention_hash"]) != sources
                or r["forward_override"] != assignment(scope)
                or r["derivatives"] != "nvfp4"
            ):
                raise ValueError("Wrong recipe")
            checked(r, "dense32", "muon", "fixed", seed)
            records.append(r)
            end = r["records"][-1]
            rows.append(
                {
                    "seed": seed,
                    "mx_forward": scope,
                    "loss": end["native"]["loss"],
                    "accuracy_pp": end["native"]["accuracy"] * 100,
                    "common_loss": end["common"]["loss"],
                    "common_accuracy_pp": end["common"]["accuracy"] * 100,
                }
            )
    match(records)
    if records and any(
        r["optim_recipe"] != records[0]["optim_recipe"] for r in records
    ):
        raise ValueError("Different Muon settings")
    if rows:
        write(root, "endpoints", rows)
    for scope in SCOPES:
        g = [r for r in rows if r["mx_forward"] == scope]
        if g:
            print(
                scope,
                len(g),
                *[
                    round(mean(r[k] for r in g), 6)
                    for k in ("loss", "accuracy_pp", "common_loss")
                ],
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("scope", nargs="?", choices=SCOPES)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    if not a.scope:
        report(a.root)
        return
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args = parameters(a.root / a.scope, "dense32", "muon", "fixed")
    args.output.mkdir(parents=True, exist_ok=True)
    ids = make_ids(args, a.tokens, False)
    digest = source_hash()
    for seed in SEEDS:
        dest = args.output / f"fixed-{seed}.json"
        if dest.exists():
            raise FileExistsError(dest)
        with scoped(a.scope):
            train.run(args, seed, ids)
        r = json.loads(dest.read_text())
        checked(r, "dense32", "muon", "fixed", seed)
        r.update(
            forward_override=assignment(a.scope),
            derivatives="nvfp4",
            intervention_hash=digest,
        )
        dest.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
        print("DONE", a.scope, seed, flush=True)
    report(a.root)


if __name__ == "__main__":
    main()
