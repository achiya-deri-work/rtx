"""Compare paired rotary with BF16 SDPA or tuned RTX MXFP8 in H128 updates."""

import argparse
import json
import time
from pathlib import Path

import torch

from .compare_situ_published_model import ROOT, compare, make_ids, settings
from .report_situ_published_model import audit
from .situ_h128_muon import Schedule


def tune(batch, seq, heads, cache):
    from rtx.autotune import AutotunePolicy, tune_mxfp8_flash_attention

    # Paired rotary produces compact Q/K. V aliases one third of the projection.
    g = torch.Generator(device="cuda").manual_seed(711)
    opts = {"device": "cuda", "dtype": torch.bfloat16, "generator": g}
    shape = (batch * seq, heads, 64)
    q, k = torch.randn((2, *shape), **opts).requires_grad_().unbind()
    v = torch.randn((batch * seq, 3, heads, 64), **opts)[:, 2].requires_grad_()
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seq
    return tune_mxfp8_flash_attention(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        max_seqlen_q=seq,
        causal=True,
        workload_samples=[[seq] * batch],
        tuning_policy=AutotunePolicy.preset("thorough"),
        autotune_cache_dir=cache,
    )


def bench(a):
    path = ROOT / "model" / "batch" / f"hpool{a.experts}x32panel.json"
    ref = json.loads(path.read_text())
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
    assert str(torch.__version__) == ref["torch"]
    a.schedules = (Schedule(**ref["schedule"]),) * 2
    a.seq, a.batch = ref["seq"], ref["tokens"] // ref["seq"]
    a.opt, a.control, a.front = "muon", "mx", "ordered_fp32"
    a.tuning, a.down_panel = ref["selected"], ref["nv"]["down_panel"]
    if getattr(a, "share_input", None):
        if (
            a.core != "packed"
            or a.prenorm is not None
            or a.dx_panel != 128
            or not (a.token_stripe and a.align_head and a.graph_cast)
        ):
            raise ValueError(
                "Shared input qualification requires the striped 32K control"
            )
        if a.experts == 128:
            from .report_situ_h128_batch import output_rows

            output_rows(path.parent)
            a.tuning = json.loads((path.parent / "oreview128.json").read_text())[
                "selected"
            ]
            assert a.tuning == dict(
                ref["selected"], outnv=["k256_full_n", *ref["selected"]["outnv"][1:]]
            )
    if a.dx_panel and (
        a.dx_panel < 0 or a.dx_panel % 128 or ref["bank"][3] % a.dx_panel
    ):
        raise ValueError("Expected an aligned dX panel dividing the model width")
    a.wide = a.profile = a.scale_pool = a.paired_core = True
    a.depth, a.seed, a.reverse = ref["depth"], ref["seed"], ref["reverse"]
    a.repeats, a.steps = ref["repeats"], ref["steps"]
    a.attention_plan = None
    if a.core in ("sdpa", "mx"):
        # RTX uses atomic dQ. Measure its SDPA control with the same setting.
        torch.use_deterministic_algorithms(False)
    ids = make_ids(
        a, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
    )
    started = time.monotonic()
    if a.core == "mx":
        a.attention_plan = tune(
            a.batch, a.seq, ref["bank"][3] // 64, a.out.with_suffix(".plans")
        )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print("attention", a.attention_plan)
    search = time.monotonic() - started
    if getattr(a, "half_panel", False) and (
        a.experts != 64 or a.dx_panel != 128 or a.core != "packed" or a.share_input
    ):
        raise ValueError("Use the E64 packed 32K control")
    r = compare(a, ids)
    audit(r)
    for name in (
        "data",
        "validation",
        "init",
        "device",
        "params",
        "tokens",
        "orders",
        "steps",
    ):
        assert r[name] == ref[name], name
    for name in (
        "schedule",
        "router",
        "selected",
        "bank",
        "nv",
        "mx_variant",
        "seq",
        "gap_s",
        "repeats",
    ):
        r[name] = ref[name]
    if a.dx_panel is not None:
        r["nv"] = dict(ref["nv"], dx_panel=a.dx_panel)
    if a.graph_cast:
        r["graph_cast"] = True
    if a.token_stripe:
        r["nv"] = dict(r["nv"], dy_tile="64x64x128_stripe64")
    if getattr(a, "half_panel", False):
        r.update(
            nv=dict(r["nv"], wide_down=False, dx_k128=False, half_panel=True),
            half_panel=True,
        )
    if getattr(a, "share_input", None):
        prior = json.loads(
            (path.parent / "dx" / f"hdxorder{a.experts}.json").read_text()
        )
        r.update(share_input=a.share_input, selected=a.tuning)
        for key in (
            "history",
            "checks",
            "nv",
            "orders",
            "mx_variant",
            "schedule",
            "init",
            "validation",
            "data",
        ):
            if r[key] != prior[key]:
                raise ValueError(f"Changed striped reference {key}")
    r.update(
        align_head=a.align_head,
        prenorm=a.prenorm,
        reference=path.name,
        front=a.front,
        paired=True,
        core=a.core,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        search_s=search,
        plan=a.attention_plan,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
    )
    with a.out.open("x") as f:
        json.dump(r, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experts", type=int, choices=(64, 128))
    parser.add_argument("core", choices=("det", "sdpa", "mx", "packed"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--align-head", action="store_true")
    parser.add_argument("--graph-cast", action="store_true")
    parser.add_argument("--token-stripe", action="store_true")
    parser.add_argument("--half-panel", action="store_true")
    parser.add_argument(
        "--share-input",
        choices=("peaks", "codes"),
        help="Compare the shared-input recipe with MXFP8, including the qualified E128 output schedule.",
    )
    parser.add_argument(
        "--dx-panel",
        type=int,
        help="Columns of routed input gradient per reduction, or 0 for full width",
    )
    parser.add_argument("--prenorm", choices=("early", "regen", "residual"))
    args = parser.parse_args()
    if args.prenorm and args.core != "packed":
        parser.error("The prenorm comparison uses the deterministic packed control")
    if args.out.exists():
        parser.error("Use a fresh output")
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
