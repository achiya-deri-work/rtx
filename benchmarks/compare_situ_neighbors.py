"""Interleave ordinary and neighboring-scale NVFP4 E128 updates at identical seeds."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from . import compare_situ_published_model as job
from .train_situ_neighbors import (
    REFERENCE,
    ROOT,
    NeighborGraph,
    configuration,
    settings,
    signature,
    study,
    write,
)

ARMS = (("nv46", "nv"), ("publish", "neighbors"))


def verify(pair, records):
    """Validate both 524-step trajectories independently against sustained runs."""
    ref = study.load(REFERENCE)
    opt = pair["opt"]
    assert pair["reference"] == signature(REFERENCE)
    assert pair["control"] == "nv46" and pair["steps"] == ref["steps"] == 524
    assert pair["reverse"] == (opt == "muon")
    assert pair["orders"] == [
        order.translate(str.maketrans("AB", "BA")) if pair["reverse"] else order
        for order in job.ORDERS
    ]
    assert pair["data"] == ref["data"] and pair["seed"] == 711
    assert pair["protocol"] == signature(ROOT / "protocol.md")
    assert pair["repeats"] == 32 and pair["gap_s"] == 4
    assert len(pair["groups"]) == 4
    assert [c["step"] for c in pair["checks"]] == [12, 140, 268, 396, 524]
    for key in ("qkv_neighbors", "o_neighbors"):
        assert pair["counts"][key] >= pair["depth"] == 4
    for key, recipe in ARMS:
        ref_run = records[recipe]
        assert ref_run["recipe"] == recipe
        for field in (
            "device",
            "torch",
            "seed",
            "opt",
            "experts",
            "init",
            "validation",
            "params",
            "protocol",
            "reference",
            "tokens",
        ):
            assert ref_run[field] == pair[field], field
        assert pair["history"][key] == ref_run["history"][:524]
        assert len(pair["phase_ms"][key]) == 16
        for group in pair["groups"]:
            assert len(group[key]) == 4 and min(group[key]) > 0
    assert records["nv"]["data"] == records["neighbors"]["data"]
    assert pair["history"]["publish"][0] != pair["history"]["nv46"][0]


def summary(pair):
    result = {"opt": pair["opt"]}
    for key, recipe in ARMS:
        # One sample from the last replay of each 32-step timed block.
        phases = pair["phase_ms"][key]
        result[recipe + "_ms"] = median(
            t for group in pair["groups"] for t in group[key]
        )
        for i, name in enumerate(("forward", "backward", "optimizer")):
            result[recipe + "_" + name + "_ms"] = median(x[i] for x in phases)
    result["time_change_pct"] = 100 * (result["neighbors_ms"] / result["nv_ms"] - 1)
    for i, g in enumerate(pair["groups"]):
        result[f"group{i + 1}_pct"] = 100 * (
            median(g["publish"]) / median(g["nv46"]) - 1
        )
    return result


def make_arm(a, key, ids):
    args = argparse.Namespace(**vars(a))
    args.neighbor_scales = key == "publish"
    return job.Arm(args, "publish", ids)


def compare(opt, root, out):
    from . import situ_neighbors  # noqa: F401

    records = {mode: study.load(root / opt / f"{mode}711.json") for _, mode in ARMS}
    ref = study.load(REFERENCE)
    a = configuration(opt, ref)
    a.steps = ref["steps"]
    a.reverse = opt == "muon"
    a.inline_phases = True
    a.neighbor_scales = True
    a.control = "nv46"
    assert torch.cuda.get_device_properties(0).name == ref["gpu"]
    assert str(torch.cuda.get_device_properties(0).uuid) == records["nv"]["device"]
    assert str(torch.__version__) == ref["torch"]
    ids = job.make_ids(a, study.scale.CORPUS, False)
    rewrite = NeighborGraph()
    assert config.post_grad_custom_pre_pass is None
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        study.scale.wide_repair_plans(),
    ):
        pair = job.compare(a, ids, arm_factory=make_arm)
    pair.update(
        counts=dict(rewrite.counts),
        reference=signature(REFERENCE),
        protocol=signature(ROOT / "protocol.md"),
        repeats=a.repeats,
        gap_s=4,
    )
    verify(pair, records)
    write(out, pair)
    print(json.dumps(summary(pair)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    dest = args.root / f"paired_{args.opt}.json"
    if dest.exists():
        p.error("Use a new output directory")
    settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        compare(args.opt, args.root, dest)
