"""Vary E128 depth or pool size, retaining the exact 32K schedule and update."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch

from . import compare_situ_published_model as job
from .report_situ_h128_dx import ROOT, load
from .situ_h128_muon import Schedule

CONTROL = ROOT / "banks/run0/precision.json"
CORPUS = Path("training_data/tinystories-train-00000.byte_tokens.npy")


def projections(root, ref):
    """Apply only the two forward choices per format from held-out screens."""
    selected = ref["selected"].copy()
    for role, name in (("out", "output"), ("qkv", "qkv")):
        result = load(root / f"{name}.json")
        if (
            result["bank"] != [128, 2048, 4, 768, 128]
            or result["torch"] != ref["torch"]
        ):
            raise ValueError("Unexpected projection screen")
        for mode in ("mx", "nv"):
            key = role + mode
            old = selected[key]
            rows = result["screen"][mode]
            if rows[0]["config"] != old or not rows[0]["exact"]:
                raise ValueError("Changed projection control")
            best = min((p for p in rows if p["exact"]), key=lambda p: p["ms"][0])
            winner = best if best["ms"][0] <= 0.985 * rows[0]["ms"][0] else rows[0]
            new = winner["config"]
            forward = dict(old, f=new["f"]) if mode == "mx" else [new[0], *old[1:]]
            if forward != new or new != result["selected"][key]:
                raise ValueError("Changed projection selection or backward")
            selected[key] = new
    return selected


def configure(a, ref):
    for key in (
        "experts",
        "seed",
        "seq",
        "opt",
        "control",
        "front",
        "graph_cast",
        "share_input",
        "align_head",
        "core",
        "prenorm",
        "repeats",
        "steps",
    ):
        setattr(a, key, ref[key])
    a.batch = a.tokens // a.seq
    a.schedules = (Schedule(**ref["schedule"]),) * 2
    a.tuning = ref["selected"]
    if getattr(a, "projections", None):
        if a.tokens != 65536 or not a.tall:
            raise ValueError("Projection screen requires the tall 64K workload")
        a.tuning = projections(a.projections, ref)
    a.down_panel = ref["nv"]["down_panel"]
    a.dx_panel = ref["nv"]["dx_panel"]
    a.token_stripe = a.wide = a.profile = a.scale_pool = a.paired_core = True
    a.attention_plan = None
    a.eval_no_grad = True
    if a.tokens == 65536 and not a.tall:
        # Explicitly reproduce the old wide-selector and striped-output fallbacks.
        a.qb_backend = "native_warp"
        a.flat_row_backend = "warp"
    # Both depth arms use the same instrumentation. The batch comparison
    # retains the separate phase capture used in the original 32K study.
    a.inline_phases = a.tokens == 32768


def wide_repair_plans():
    """Scope plan construction to one benchmark process with a cold cache."""
    from functools import partial
    from unittest.mock import patch

    from rtx import _routing_hard as hard

    factory = partial(hard.HardRoutingPlan, wide_repair=True)
    return patch.object(hard, "HardRoutingPlan", factory)


def bench(a):
    ref = load(CONTROL)
    configure(a, ref)
    if getattr(a, "rotary_panels", None):
        if not a.hidden_panels or a.bank_winners or a.dense_muon_control:
            raise ValueError("QKV panels require the registered E128 precision pair")
        from .report_situ_rotary_panels import screen

        folder = a.rotary_panels
        selected = {}
        gpu = int(a.reverse)
        record = load(folder.parent / f"update{gpu}registered.json")
        assert record["tokens"] == a.tokens and record["device"] == str(
            torch.cuda.get_device_properties(0).uuid
        )
        for mode in ("mx", "nv"):
            candidates = list(
                screen(folder / f"{mode}{gpu}attn.json", record, mode == "mx", True)
            )
            best = min(candidates, key=lambda row: row["us"])
            if best["order"] != "stream" or best["wins"] < 9 or best["speed"] < 1.03:
                raise ValueError(
                    "Expected a repeatable gain including the attention consumer"
                )
            selected[mode] = (best["rows"], best["tile"])
        a.rotary_panels = selected
    same_precision = getattr(a, "dense_muon_control", False)
    if same_precision:
        if not (a.group_dense_muon and a.share_dy and a.wide and a.opt == "muon"):
            raise ValueError(
                "The optimizer control requires grouped Muon and shared gradients"
            )
        # Both arms build the published NVFP4 model with the wide router.
        # The original arm retains the serial dense optimizer.
        a.control = "serial"
    if (
        str(torch.__version__) != ref["torch"]
        or torch.cuda.get_device_name() != ref["gpu"]
    ):
        raise ValueError("Changed runtime")
    banks = getattr(a, "bank_winners", None)
    if banks:
        if not a.hidden_panels:
            raise ValueError("Use --hidden-panels with the E128 bank winners")
        gpu = int(a.reverse)

        def winner(name):
            selected = load(banks / f"{name}{gpu}" / "reload.json")
            if (
                selected["tokens"] != a.tokens
                or selected["device"] != str(torch.cuda.get_device_properties(0).uuid)
                or selected["trials"]
            ):
                raise ValueError("Wrong winner geometry, device or cache state")
            return selected["winner"]

        a.bank_plan = winner("routed")
        a.tuning = dict(a.tuning, sharednv=winner("shared"))
        if (
            a.bank_plan["adjoint"] not in ("paired_panel", "paired_stream")
            or a.tuning["sharednv"]["adjoint_path"] != "paired_panel"
        ):
            raise ValueError("Expected qualified E128 winners")
    ids = job.make_ids(a, CORPUS, False)
    with ExitStack() as stack:
        panels = getattr(a, "hidden_panels", False)
        if panels:
            from .situ_hidden_panels import count_panels

            if not banks:
                a.bank_plan = dict(ref["nv"], adjoint="paired_panel")
                if a.half_panel:
                    a.bank_plan.update(wide_down=False, dx_k128=False, half_panel=True)
                a.tuning = dict(
                    a.tuning,
                    sharednv=dict(a.tuning["sharednv"], adjoint_path="paired_panel"),
                )
            routed = (
                (65536, True, False)
                if a.bank_plan["adjoint"] == "paired_panel"
                else None
            )
            shared = (16384, True, a.tokens == 32768)
            hits = stack.enter_context(count_panels(routed, shared))
        wide = getattr(a, "wide_repair", False)
        if wide:
            if a.tokens == 65536 and not (a.tall and a.projections):
                raise ValueError("64K repair requires the retuned tall control")
            stack.enter_context(wide_repair_plans())
        counts = None
        if same_precision:
            from torch._inductor import config

            from .situ_share_dy import ShareGradient

            rewrite = ShareGradient()
            if config.post_grad_custom_pre_pass is not None:
                raise RuntimeError("Expected an unused post-gradient pass")
            stack.enter_context(
                config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False)
            )
            counts = rewrite.counts
        elif getattr(a, "share_dy", False):
            from .situ_share_dy import share_gradient

            counts = stack.enter_context(share_gradient())
        r = job.compare(a, ids)
        if panels:
            assert hits["shared"] >= a.depth and hits["routed"] == (
                hits["shared"] if routed else 0
            )
            r["hidden_panels"] = {
                "shared": shared,
                "routed": routed,
                "calls": dict(hits),
            }
    if wide:
        r["wide_repair"] = True
    if getattr(a, "qk_tiles", 1) != 1:
        r["qk_tiles"] = a.qk_tiles
    if getattr(a, "bf16_router", False):
        r["router_projection"] = "bf16_fp32"
    if getattr(a, "group_dense_muon", False):
        r["group_dense_muon"] = True
    if counts is not None:
        r["share_dy"] = dict(counts)
    for key in (
        "schedule",
        "router",
        "front",
        "nv",
        "mx_variant",
        "seq",
        "gap_s",
        "repeats",
        "graph_cast",
        "share_input",
        "align_head",
        "prenorm",
        "core",
        "plan",
    ):
        r[key] = ref[key]
    e, _, k, d, h = ref["bank"]
    if getattr(a, "half_panel", False):
        r.update(
            nv=dict(ref["nv"], wide_down=False, dx_k128=False, half_panel=True),
            half_panel=True,
        )
    r.update(
        selected=a.tuning,
        tall=a.tall,
        eval_no_grad=a.eval_no_grad,
        bank=[e, a.tokens * k // e, k, d, h],
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    if panels:
        r["nv"] = a.bank_plan
    if getattr(a, "rotary_panels", None):
        r["rotary_panels"] = a.rotary_panels
    with a.out.open("x") as f:
        json.dump(r, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--depth", type=int, choices=(4, 8), default=4)
    p.add_argument("--tokens", type=int, choices=(32768, 65536), default=32768)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--tall", action="store_true")
    p.add_argument("--projections", type=Path)
    p.add_argument("--wide-repair", action="store_true")
    p.add_argument("--half-panel", action="store_true")
    p.add_argument("--share-dy", action="store_true")
    p.add_argument("--qk-tiles", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--bf16-router", action="store_true")
    p.add_argument("--group-dense-muon", action="store_true")
    p.add_argument("--dense-muon-control", action="store_true")
    p.add_argument("--hidden-panels", action="store_true")
    p.add_argument("--rotary-panels", type=Path)
    p.add_argument("--bank-winners", type=Path)
    p.add_argument("--audit-boundaries", action="store_true")
    args = p.parse_args()
    if args.half_panel and not (args.wide_repair and args.tokens == 65536):
        p.error("Half-panel comparison requires 64K and wide repair")
    if args.out.exists():
        p.error("Use a fresh output")
    job.settings()
    if args.tall and args.tokens != 65536:
        p.error("The tall column candidate requires 65,536 rows")
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
