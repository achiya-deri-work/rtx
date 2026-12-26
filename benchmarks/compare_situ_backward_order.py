"""Matched scheduling opportunities for the E128 current and delayed paths."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from .compare_situ_adam_pack import TrainingSeeds, build, equal, grid, pair, pub, valid
from .profile_situ_writeback import profile
from .situ_backward_order import InputFirst


def run(reverse):
    shape, base, _ = grid.registered(3)
    plan = replace(
        base, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
    )
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    runs = {}
    modes = ("dynamic", "dynamic_first", "staged", "staged_first")
    counts = {}
    for key in modes[::-1] if reverse else modes:
        mode, _, first = key.partition("_")
        rewrite = (InputFirst if first else TrainingSeeds)(
            ("routed",), share_gradient=False
        )
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            part = build(mode, {"nv": plan}, work, ref)
        assert rewrite.counts["routed"] == 1 and rewrite.counts["input_first"] == int(
            bool(first)
        )
        counts[key] = dict(rewrite.counts)
        part.opt.restore(work[0][1:3])
        runs[key] = part
        print("built", key, flush=True)
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    args, ids, inv, dy = work
    for seed in (811, 812, 813):
        torch.manual_seed(seed)
        with torch.no_grad():
            args[0].normal_()
            dy.normal_(std=0.01)
            ids.add_(1).remainder_(len(args[0]))
            inv.copy_(inv.roll(1, 0))
        states = {}
        for key, part in runs.items():
            torch.manual_seed(seed)
            part.replay()
            valid(part)
            states[key] = torch.cuda.get_rng_state()
        for mode in ("dynamic", "staged"):
            equal(runs[mode], runs[mode + "_first"])
            assert torch.equal(states[mode], states[mode + "_first"])
    print("verified", flush=True)
    pairs = {}
    trials = [
        ("staged", "staged_first"),
        ("dynamic", "dynamic_first"),
        ("dynamic_first", "staged_first"),
        ("dynamic", "staged_first"),
    ]
    for a, b in trials[::-1] if reverse else trials:
        groups = pair(runs, args[1:3], a, b, reverse, traffic, exact=b == a + "_first")
        pairs[a + "-" + b] = groups
        print(
            a,
            b,
            [
                round(
                    median(
                        median(t[j] for t in g[a]) / median(t[j] for t in g[b])
                        for g in groups
                    ),
                    5,
                )
                for j in range(4)
            ],
            flush=True,
        )
    traces = {k: profile(arm, traffic, False) for k, arm in runs.items()}
    return {
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "counts": counts,
        "pairs": pairs,
        "traces": traces,
        "resident_bytes": {k: arm.peak for k, arm in runs.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
