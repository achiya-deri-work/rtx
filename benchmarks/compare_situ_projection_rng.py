"""Test projection rounding on actual E128 updates, including optimizer state."""

import argparse
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from . import compare_situ_published_model as job
from .situ_partner_rng import TrainingSeeds
from .situ_share_dy import _READERS
from .train_situ_neighbors import (
    REFERENCE,
    ROOT,
    configuration,
    settings,
    signature,
    study,
    write,
)


def compare(opt, roles, path, mx=False):
    ref = study.load(REFERENCE)
    a = configuration(opt, ref)
    a.steps = ref["steps"]
    a.control = "mx" if mx else "materialized"
    a.reverse = opt == "muon"
    a.inline_phases = True
    a.neighbor_scales = False
    assert torch.cuda.get_device_properties(0).name == ref["gpu"]
    assert str(torch.__version__) == ref["torch"]
    ids = job.make_ids(a, study.scale.CORPUS, False)
    arm_counts = {}

    def build(args, key, batches):
        # Force both backwards through the pass even with identical model code.
        torch._dynamo.reset()
        requested = roles if key == "publish" else ()
        rewrite = TrainingSeeds(requested)
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            arm = job.Arm(args, "mx" if key == "mx" else "publish", batches)
        counts = rewrite.counts
        for name in _READERS:
            if ("situ_" in name) == (key != "mx"):
                assert counts[name] >= a.depth, counts
        for role in ("qkv", "o", "shared", "routed"):
            assert counts[role] == (a.depth if role in requested else 0), counts
        arm_counts[key] = dict(counts)
        return arm

    assert config.post_grad_custom_pre_pass is None
    with study.scale.wide_repair_plans():
        pair = job.compare(a, ids, arm_factory=build)
    assert all(
        pair[k] == ref[k] for k in ("seed", "params", "data", "init", "validation")
    )
    for name, history in pair["history"].items():
        recipe = "mx" if name == "mx" else "nv"
        long_run = study.load(ROOT / opt / f"{recipe}711.json")
        assert pair["device"] == long_run["device"]
        assert history == long_run["history"][:524]
        if opt == "muon":
            role = "mx" if name == "mx" else "publish"
            assert history == ref["history"][role]
            for test, old in zip(pair["checks"], ref["checks"], strict=True):
                assert test["validation"][name] == old["validation"][role]
    pair.update(
        counts=arm_counts,
        roles=roles,
        reference=signature(REFERENCE),
        repeats=a.repeats,
        gap_s=4,
    )
    write(path, pair)
    for key, counts in arm_counts.items():
        print(
            key,
            median(t for group in pair["groups"] for t in group[key]),
            list(map(median, zip(*pair["phase_ms"][key], strict=True))),
            counts,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("out", type=Path)
    p.add_argument("--mx", action="store_true")
    p.add_argument(
        "--roles",
        nargs="+",
        choices=("qkv", "o", "shared", "routed"),
        default=["qkv", "o"],
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output path")
    settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        compare(args.opt, tuple(args.roles), args.out, args.mx)
