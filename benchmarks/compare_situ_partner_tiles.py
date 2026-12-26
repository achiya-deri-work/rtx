"""Check inline stochastic rounding and partner schedules on E128 updates."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.kernels import situ_grouped_scatter

from . import compare_situ_pack_policy as policies
from . import situ_pack_word as words
from .situ_partner_rng import TrainingSeeds

screen = policies.screen
OPTIONS = {
    "inline": {},
    "stripe": {"dy_tile": "64x64x128_stripe64"},
    "parallel": {"dy_tile": "64x64x128_parallel"},
    "wide": {"adjoint": "paired_wide"},
    "paired": {"adjoint": "paired"},
    "panel": {"adjoint": "paired_panel"},
    "narrow": {"x_tile": "64x32x128"},
    "large": {"z_tile": "64x64x256"},
    "dx": {"dx_panel": 128},
}


WORD = {
    "word": (words.Bank, words.WarpScatter),
    "both": (words.Bank, words.Scatter),
    "bothpair": (words.PairBank, words.PairScatter),
    "wordpair": (words.PairBank, words.WarpScatter),
    "scatter": (words.StreamingSquareWeights, words.Scatter),
    "scatterpair": (words.StreamingSquareWeights, words.PairScatter),
}


def compare(args):
    meta = {}

    def candidate(name, plans, work, ref, opt):
        policy, _, option = name.partition("-")
        schedule = replace(plans["nv"], **OPTIONS[option])
        rewrite = TrainingSeeds(("routed",), share_gradient=False)
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            if policy in WORD:
                bank, scatter = WORD[policy]
                with (
                    patch.object(policies.square, "StreamingSquareWeights", bank),
                    patch.object(situ_grouped_scatter, "WarpScatter", scatter),
                ):
                    result = screen.grid.build(
                        name, dict(plans, nv=schedule), work, ref, opt, "registered"
                    )
            elif policy == "normal":
                result = screen.grid.build(
                    name, dict(plans, nv=schedule), work, ref, opt, "registered"
                )
            else:
                result = policies.candidate(
                    policy, dict(plans, nv=schedule), work, ref, opt
                )
        print(name, rewrite.counts, flush=True)
        assert rewrite.counts["routed"] == 1
        meta[name] = {
            "policy": policy,
            "nv": asdict(schedule),
            "counts": dict(rewrite.counts),
        }
        return result

    assert config.post_grad_custom_pre_pass is None
    with (
        patch.object(screen, "candidate", candidate),
        patch.object(policies.pub, "Update", policies.CuTeUpdate),
    ):
        data = screen.compare(
            args.opt, args.modes, args.pair, args.reverse, args.pressure
        )
    data["variants"] = meta
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opt", choices=("adamw", "cute"))
    p.add_argument("modes", nargs="+")
    p.add_argument("--pair")
    p.add_argument("--pressure", action="store_true")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists() or (args.pair and args.pair not in args.modes):
        p.error("Choose a fresh output path and a screened pair")
    with torch.cuda.stream(torch.cuda.Stream()):
        data = compare(args)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
