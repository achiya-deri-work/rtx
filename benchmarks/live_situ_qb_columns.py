"""Paired training with the E128 cutoff and expert-major column selector."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from . import eden_sparse
from . import live_situ_mx_output as live
from . import situ_qb_columns as qb
from .situ_muon_symmetric import install

pair = live.pair


def run(opt, warps):
    vector, lanes = (8, 16) if opt == "muon" else (4, 32)
    with (
        install(True),
        patch.object(eden_sparse, "saved_situ_experts", live.saved),
        patch.object(
            pair.live.study.inline,
            "TrainingSeeds",
            partial(live.Matched, vector=vector, lanes=lanes),
        ),
        patch.object(
            qb.hard,
            "_initialize_native",
            side_effect=partial(qb.initialize, warps=warps),
        ) as init,
    ):
        doc = pair.run(opt)
        assert init.call_count
        doc.update(
            warps=warps,
            plans=init.call_count,
            vector=vector,
            lanes=lanes,
            fusion=live.signatures(),
            routing=pair.signature(Path(qb.__file__)),
            driver=pair.signature(Path(__file__)),
        )
    live.report.audit(doc, opt)
    for clock in ("gpu_ms", "train_ms", "wall_ms"):
        print(live.report.by_clock(doc, clock), flush=True)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("--warps", type=int, choices=(4, 8, 16, 32), default=8)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        pair.control.write(args.out, run(args.opt, args.warps))
