"""Check cooperative packing with inline rounding on both NVFP4 arms."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_partner_tiles as layer
from . import situ_delay_bank as delay
from .situ_dual_fit import METHODS, SCATTER, Paired, Scalar


class PairedDown(Paired):
    forward_store = forward_scale_store = layer.screen.KEEP


class ScalarDown(Scalar):
    forward_store = forward_scale_store = layer.screen.KEEP


class PairedCold(Paired):
    backward_store = backward_scale_store = layer.policies.EARLY


class PairedColdDown(PairedDown):
    backward_store = backward_scale_store = layer.policies.EARLY


# Only the down bank retains high priority until its panel GEMM has finished.
# The ordinary release kernel returns the 6 MiB of consumed tiles to normal.
BANKS = {
    "pd": (Paired, PairedDown),
    "sd": (Scalar, ScalarDown),
    "pc": (PairedCold, PairedColdDown),
    "pg": (PairedCold, PairedDown),
    "pdkeep": (Paired, PairedDown),
    "pcold": (PairedCold, PairedCold),
}


def compare(a):
    policies = layer.policies
    grid = layer.screen.grid
    original = grid.build
    old_candidate = policies.candidate
    baseline = {}

    def build(key, *args):
        if key != "nv":
            return original(key, *args)
        rewrite = layer.TrainingSeeds(("routed",), share_gradient=False)
        with layer.config.patch(
            post_grad_custom_pre_pass=rewrite, fx_graph_cache=False
        ):
            run = original(key, *args)
        assert rewrite.counts["routed"] == 1
        baseline.update(rewrite.counts)
        return run

    def candidate(policy, *args):
        if policy in delay.MODES:
            return delay.build(grid, policy, *args)
        if policy not in BANKS:
            return old_candidate(policy, *args)
        mode = "down_release" if policy in ("pd", "sd", "pc", "pg") else "down"
        with patch.dict(policies.PLANS, {mode: BANKS[policy]}):
            return old_candidate(mode, *args)

    choices = {
        k: (v, SCATTER.get(k, layer.words.WarpScatter)) for k, v in METHODS.items()
    }
    with (
        patch.dict(layer.WORD, choices),
        patch.object(grid, "build", build),
        patch.object(policies, "candidate", candidate),
    ):
        data = layer.compare(a)
    data["inline_baseline"] = baseline
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opt", choices=("cute", "adamw"))
    p.add_argument("modes", nargs="+")
    p.add_argument("--pair")
    p.add_argument("--pressure", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists() or (a.pair and a.pair not in a.modes):
        p.error("Use a fresh path and a screened pair")
    with torch.cuda.stream(torch.cuda.Stream()):
        data = compare(a)
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
