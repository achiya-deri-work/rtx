"""Complete the two-by-three E36 precision study with the archived training recipe."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .eden_banks import identity, paired, settings
from .eden_matrix import OPTIMIZERS, SEEDS, make_ids
from .report_eden_banks import audit

SOURCE = "dd449cb9c57f3afbdbfa8d97b64e5a5c5a67ce711cdc78dbd1960992dd319b72"
STEPS = 600
# projection mode, SiTU policy
COMBINATIONS = {
    "projection": ("fixed", "mx"),
    "situ_dynamic": ("mx", "dynamic"),
    "situ_constant": ("mx", "constant"),
}


def signature():
    return hashlib.sha256(Path(__file__).read_bytes() + SOURCE.encode()).hexdigest()


def make(root, opt, case):
    proj, bank = COMBINATIONS[case]
    args = settings(root, opt, bank, STEPS)
    args.mlp_precision = args.projections
    args.projections = proj
    args.output = root / opt / case
    return args


def dest(root, opt, case, seed):
    return root / opt / case / f"{COMBINATIONS[case][0]}-{seed}.json"


def validate(row, controls, opt, case, seed):
    proj, bank = COMBINATIONS[case]
    ref = controls[opt, bank, seed]
    # Keep the SiTU recipe and require an actual switch in projection mode.
    if proj == ref["projections"]:
        raise ValueError("No precision intervention")
    expected = {k: v for k, v in ref.items() if k != "records"}
    expected.update(projections=proj, cross=case, cross_driver=signature())
    if expected != {k: v for k, v in row.items() if k != "records"}:
        raise ValueError("Changed training inputs, settings or source")
    paired([ref, row])
    rows = row["records"]
    if [r["step"] for r in rows] != list(range(0, STEPS + 1, 100)):
        raise ValueError("Missing checkpoint")
    if rows[0]["bank_ranges"] != ref["records"][0]["bank_ranges"]:
        raise ValueError("Different initial bank tiles")
    for r in rows:
        for key in ("native", "common"):
            if not 0 < r[key]["loss"] < math.inf or not 0 <= r[key]["accuracy"] <= 1:
                raise ValueError("Invalid validation")
        if r["step"] and not (
            0 < r["train_loss"] < math.inf
            and 0 <= r["grad_norm_mean"] <= r["grad_norm_max"] < math.inf
            and 0 <= r["clipped"] <= 100
            and r["peak_allocated"] > 0
        ):
            raise ValueError("Invalid training")
        if r["step"] > 100 and not 0 < r["tokens_per_second"] < math.inf:
            raise ValueError("Invalid steady rate")
        for name in ("gate", "up", "down"):
            t = r["bank_ranges"][name]
            if (
                t["tiles"] != ref["records"][0]["bank_ranges"][name]["tiles"]
                or not 0 < t["max"] < math.inf
            ):
                raise ValueError("Incomplete tile coverage")
    for k in ("qkv_range", "out_range"):
        if rows[-1][k]["elements"] != 6 * 7680 * 768 * 16:
            raise ValueError("Missing held-out activations")
    return row


def run(base, root, opt, tokens):
    import torch

    from .train_dense_situ import digest
    from .train_eden_projection import run as train

    if identity() != SOURCE:
        raise ValueError("Apply the E36 study patch in a scratch copy")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    controls = audit(base, STEPS, SOURCE)
    ids = make_ids(settings(root, opt, "mx", STEPS), tokens, False)
    if digest([ids]) != controls[opt, "mx", SEEDS[0]]["tokens_hash"]:
        raise ValueError("Changed targets")
    ordered = tuple(COMBINATIONS)
    driver = signature()
    for offset, seed in enumerate(SEEDS):
        for case in ordered[offset:] + ordered[:offset]:
            args = make(root, opt, case)
            path = dest(root, opt, case, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                print("START", opt, case, seed, flush=True)
                torch.compiler.reset()
                train(args, seed, ids)
                row = json.loads(path.read_text())
                row.update(
                    bank_source=SOURCE,
                    bank_policy=COMBINATIONS[case][1],
                    cross=case,
                    cross_driver=driver,
                )
                if identity() != SOURCE:
                    raise ValueError("Source changed during training")
                validate(row, controls, opt, case, seed)
                tmp = path.with_suffix(".verified")
                tmp.write_text(json.dumps(row, indent=1, allow_nan=False) + "\n")
                tmp.replace(path)
            row = validate(json.loads(path.read_text()), controls, opt, case, seed)
            print("VERIFIED", opt, case, seed, row["records"][-1]["native"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument("--tokens", type=Path, required=True)
    a = p.parse_args()
    run(a.base, a.root, a.opt, a.tokens)
