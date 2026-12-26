"""Change only QKV or only O precision on the archived E36 training recipe."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_eden_projection as train
from .eden_banks import identity, paired, settings
from .eden_banks_cross import SOURCE, STEPS
from .eden_matrix import OPTIMIZERS, SEEDS, make_ids
from .report_eden_banks_cross import load
from .train_dense_situ import digest

SPLIT = {"qkv": ("fixed", "mx"), "o": ("mx", "fixed")}


class SplitProjection(train.Projection):
    """The archived evaluator sets all projections to BF16 and back as a group."""

    def __init__(self, layer, mode, stack, compact_o, tokens):
        if not stack or compact_o or tokens != 7680:
            raise ValueError("Unexpected projection setup")
        self.case = mode
        self.slot = {(2304, 768): 0, (768, 768): 1}[tuple(layer.weight.shape)]
        self.native = SPLIT[mode][self.slot]
        super().__init__(layer, self.native, stack, compact_o, tokens)

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, mode):
        if mode not in (self.case, self.native, "bf16"):
            raise ValueError("Unexpected mode")
        self._mode = "bf16" if mode == "bf16" else self.native


def signature():
    return hashlib.sha256(Path(__file__).read_bytes() + SOURCE.encode()).hexdigest()


def dest(root, opt, case, seed):
    return root / opt / case / f"{case}-{seed}.json"


def validate(row, ref, opt, case, seed):
    if (
        ref["seed"] != seed
        or ref["projections"] != "mx"
        or ref["optimizer"] != ("AdamW" if opt == "adamw" else "Muon+AdamW")
    ):
        raise ValueError("Wrong reference")
    expected = {k: v for k, v in ref.items() if k != "records"}
    expected.update(
        projections=case, split_driver=signature(), native_modes=list(SPLIT[case]) * 6
    )
    if expected != {k: v for k, v in row.items() if k != "records"}:
        raise ValueError("Unmatched split")
    paired([ref, row])
    rows = row["records"]
    if [r["step"] for r in rows] != list(range(0, STEPS + 1, 100)) or rows[0][
        "bank_ranges"
    ] != ref["records"][0]["bank_ranges"]:
        raise ValueError("Wrong checkpoints or initial banks")
    for r in rows:
        for k in ("native", "common"):
            if not (0 < r[k]["loss"] < math.inf and 0 <= r[k]["accuracy"] <= 1):
                raise ValueError("Invalid evaluation")
        if r["step"] and not (
            0 < r["train_loss"] < math.inf
            and 0 <= r["grad_norm_mean"] <= r["grad_norm_max"] < math.inf
            and 0 <= r["clipped"] <= 100
            and r["peak_allocated"] > 0
        ):
            raise ValueError("Invalid training")
        if r["step"] > 100 and not 0 < r["tokens_per_second"] < math.inf:
            raise ValueError("Missing timing")
    for key in ("qkv_range", "out_range"):
        if rows[-1][key]["elements"] != 6 * 7680 * 768 * 16:
            raise ValueError("Missing projection inputs")
    return row


def run(base, root, opt, tokens):
    if identity() != SOURCE:
        raise ValueError("Restore the archived E36 recipe in scratch")
    controls = load(base / "e36", base / "e36_cross")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    ids = make_ids(settings(root, opt, "mx", STEPS), tokens, False)
    if digest([ids]) != controls[opt, "mx", 711]["tokens_hash"]:
        raise ValueError("Changed dataset")
    driver = signature()
    for i, seed in enumerate(SEEDS):
        for case in ("qkv", "o") if i % 2 == 0 else ("o", "qkv"):
            ref = controls[opt, "mx", seed]
            path = dest(root, opt, case, seed)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                args = settings(root, opt, "mx", STEPS)
                args.mlp_precision = "mx"
                args.projections = case
                args.output = path.parent
                torch.compiler.reset()
                modules = []

                def build(*args, modules=modules, **kwargs):
                    op = SplitProjection(*args, **kwargs)
                    modules.append(op)
                    return op

                with patch.object(train, "Projection", build):
                    train.run(args, seed, ids)
                row = json.loads(path.read_text())
                row.update(
                    bank_source=identity(),
                    bank_policy="mx",
                    split_driver=driver,
                    native_modes=[op.mode for op in modules],
                )
                validate(row, ref, opt, case, seed)
                tmp = path.with_suffix(".verified")
                tmp.write_text(json.dumps(row, indent=1, allow_nan=False) + "\n")
                tmp.replace(path)
            row = validate(json.loads(path.read_text()), ref, opt, case, seed)
            print("VERIFIED", opt, case, seed, row["records"][-1]["native"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument("--tokens", type=Path, required=True)
    a = p.parse_args()
    run(a.base, a.root, a.opt, a.tokens)
