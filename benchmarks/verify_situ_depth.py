"""Time only the single-forward SiTU depth choices on complete D512 updates."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import compare_down_updates as full
from . import masked_situ_depth as study
from . import report_gate_grid as grid


def training(root, opt, seed, *, down):
    assert down and seed == 741
    runs = grid.training(grid.DEFAULT, opt, seed, down=True)
    cases = {"nn": runs["nn"], "near_all": runs["near"]}
    for mode in study.TIMED:
        if mode not in cases and mode != "mx":
            r = json.loads((root / f"{opt}{seed}_{mode}.json").read_bytes())
            assert r["grad"] == mode and r["study"] == study.hashes()
            assert all(
                r[k] == runs["near"][k]
                for k in (
                    "device",
                    "seed",
                    "torch",
                    "opt",
                    "init",
                    "data",
                    "validation",
                    "rng",
                    "extra",
                )
            )
            cases[mode] = r
    return cases


def hashes():
    return {
        **study.hashes(),
        Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=study.train.OPTS)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    study.train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=128),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(full.study.parent, "build", study.build),
        patch.object(full, "OPTIONS", study.TIMED),
        patch.object(full.study, "hashes", hashes),
        patch.object(full.report, "training", training),
    ):
        r = full.run(args.opt, args.root)
        with (args.root / f"updates_{args.opt}.json").open("x") as f:
            json.dump(r, f, allow_nan=False)
