"""Trace 12 graph updates from each verified H128 model, after warmup."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch

from .compare_situ_published_model import Arm, make_ids, settings
from .situ_h128_muon import Schedule


def trace(source):
    record = json.loads(source.read_text())
    with ExitStack() as stack:
        panels = record.get("hidden_panels")
        if panels:
            from .situ_hidden_panels import count_panels

            hits = stack.enter_context(count_panels(panels["routed"], panels["shared"]))
        if record.get("wide_repair"):
            from .compare_situ_h128_scale import wide_repair_plans

            stack.enter_context(wide_repair_plans())
        if record.get("share_dy"):
            from .situ_share_dy import share_gradient

            stack.enter_context(share_gradient())
        replay(record)
        if panels:
            assert hits["shared"] >= record["depth"] and hits["routed"] == (
                hits["shared"] if panels["routed"] else 0
            )


def replay(record):
    if record["control"] != "mx":
        raise ValueError("Expected full MXFP8 comparison")
    args = argparse.Namespace(
        seed=record["seed"],
        depth=record["depth"],
        opt=record["opt"],
        experts=record["experts"],
        steps=record["steps"],
        seq=512,
        batch=record["tokens"] // 512,
        wide=record.get("router") == "wide" or "matched_wide" in record,
    )
    if "schedule" in record:
        assert args.opt == "muon" and args.wide
        args.schedules = (Schedule(**record["schedule"]),) * 2
    if "bank" in record:
        args.scale_pool = True
        args.group_dense_muon = record.get("group_dense_muon", False)
        args.bf16_router = record.get("router_projection") == "bf16_fp32"
        args.qk_tiles = record.get("qk_tiles", 1)
        args.half_panel = record.get("half_panel", False)
        args.down_panel = record["nv"]["down_panel"]
        args.dx_panel = record["nv"]["dx_panel"]
        args.graph_cast = record.get("graph_cast", False)
        args.share_input = record.get("share_input")
        args.token_stripe = record["nv"]["dy_tile"] == "64x64x128_stripe64"
        if record.get("paired") or args.share_input:
            if not record["deterministic"] or record["core"] not in ("det", "packed"):
                raise ValueError("An exact replay requires the deterministic BF16 core")
            args.align_head = record.get("align_head", False)
            args.prenorm = record.get("prenorm")
            args.core = record["core"]
            args.paired_core = True
            args.attention_plan = None
            if record.get("tall") is False and record["tokens"] == 65536:
                args.qb_backend = "native_warp"
                args.flat_row_backend = "warp"
        elif "matched_streaming" not in record:
            args.flat_row_backend = "warp"
            if args.experts == 128 and "matched_narrow" not in record:
                args.qb_backend = "native_warp"
        args.tuning = record["selected"]
        if record.get("hidden_panels"):
            args.bank_plan = record["nv"]
            if (
                record["nv"]["adjoint"] == "paired_stream"
                and record["hidden_panels"]["routed"]
            ):
                # Original prototype recorded its parent plans.
                args.bank_plan = dict(args.bank_plan, adjoint="paired_panel")
                args.tuning = dict(
                    args.tuning,
                    sharednv=dict(args.tuning["sharednv"], adjoint_path="paired_panel"),
                )
        args.front = record["front"]
        assert str(torch.cuda.get_device_properties(0).uuid) == record["device"]
    ids = make_ids(
        args, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
    )
    arms = [Arm(args, k, ids) for k in record["history"]]
    for arm in arms:
        assert arm.init == record["init"]
        assert arm.history == record["history"][arm.key][:12]
        if "bank" in record:
            assert all(
                layer.mlp.capacity == record["bank"][1] for layer in arm.model.layers
            )
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for i in range(12, 24):
        for arm in arms:
            torch.cuda.set_rng_state(arm.rng)
            arm.replay.buf.copy_(ids[i])
            with torch.cuda.nvtx.range(f"situ_E{args.experts}_{arm.key}_{args.opt}"):
                arm.replay.graph.replay()
            arm.rng = torch.cuda.get_rng_state()
            arm.history.append([x.item() for x in arm.replay.metrics])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    for arm in arms:
        assert arm.history == record["history"][arm.key][:24]
        print("verified", arm.key, len(arm.history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        trace(parser.parse_args().source)
