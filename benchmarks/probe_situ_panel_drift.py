"""Locate the first E128 Muon 713 history difference in the two schedule changes."""

import argparse
import gc
import json
from pathlib import Path

import torch
from torch._inductor import config

from .compare_situ_published_model import Arm, settings
from .situ_dense_muon import replay_batched_norms
from .train_situ_panels import (
    EARLIER,
    REFERENCE,
    STUDY,
    ShareGradient,
    load,
    scale,
    stream,
)


def probe(path, labels):
    ref = load(REFERENCE)
    old = load(EARLIER / "muon/bf16_fp32_713.json")
    new = load(STUDY / "muon/publish713.json")
    assert old["init"] == new["init"] and old["data"] == new["data"]
    assert str(torch.cuda.get_device_properties(0).uuid) == new["device"]
    a = argparse.Namespace(tokens=32768, tall=False, depth=4)
    scale.configure(a, ref)
    a.seed = 713
    a.steps = 4500
    a.bf16_router = True
    a.inline_phases = False
    a.qk_tiles = ref["qk_tiles"]
    ids = stream(a, a.seed)
    rows = {}
    for label in labels:
        serial, shared, routed = label
        a.group_dense_muon = serial == "g"
        a.bank_plan = dict(
            ref["nv"], adjoint="paired_panel" if routed == "p" else "paired_stream"
        )
        a.tuning = dict(
            ref["selected"],
            sharednv=dict(
                ref["selected"]["sharednv"],
                adjoint_path="paired_panel" if shared == "p" else "paired_wide",
            ),
        )
        gc.collect()
        torch.cuda.empty_cache()
        print("start", label, flush=True)
        arm = Arm(a, "publish", ids)
        assert arm.init == new["init"]
        assert (arm.opt.dense_plan is not None) == a.group_dense_muon
        for layer in arm.model.layers:
            assert layer.mlp.plan.adjoint == a.bank_plan["adjoint"]
            assert (
                layer.mlp.shared_schedule.adjoint_path
                == a.tuning["sharednv"]["adjoint_path"]
            )
        for stop in (100, 200, 300, 400, 500, 524, 525, 526, 600):
            arm.advance(stop - arm.cursor)

        def first(rec, history=arm.history):
            return next(
                (
                    i
                    for i, (actual, expected) in enumerate(
                        zip(history, rec["history"][:600], strict=True), 1
                    )
                    if actual != expected
                ),
                None,
            )

        rows[label] = {
            "first_vs_previous": first(old),
            "first_vs_registered": first(new),
            "history": arm.history,
        }
        print(label, first(old), first(new), flush=True)
        del arm
    with path.open("x") as f:
        json.dump(rows, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "arms", nargs="+", choices=("gpp", "spp", "gww", "sww", "gwp", "gpw")
    )
    args = parser.parse_args()
    settings()
    with (
        replay_batched_norms(),
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
        config.patch(post_grad_custom_pre_pass=ShareGradient(), fx_graph_cache=False),
        scale.wide_repair_plans(),
    ):
        probe(args.out, args.arms)
