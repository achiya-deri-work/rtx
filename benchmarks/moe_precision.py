"""Compiled routed-only 36 x H128, K6. Compare router arithmetic and projection formats."""

import argparse
import json
from pathlib import Path

import torch

import rtx
from benchmarks.cute49_trials import graph, measure
from benchmarks.pingpong_layers import moe


def run(n, quick, prepared=False):
    torch.manual_seed(604)
    d, h = 768, 128
    x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    models = {}
    outputs = {}
    graphs = {"train": {}, "forward": {}}
    errors = {}
    overlap = {}
    arms = (
        "base",
        "stock",
        "bf16_fp32",
        "bf16_projection",
        "bf16",
        "nvfp4",
        "grouped_mx",
    )
    if prepared:
        arms = ("base", "mx_saved", "nvfp4", "four_over_six", "legacy", "dense")
    for name in arms:
        print("preparing", name, flush=True)
        if name in ("nvfp4", "legacy", "dense", "four_over_six", "grouped_mx"):
            model = rtx.BalancedMoE(
                d,
                36,
                h,
                top_k=6,
                shared_hidden_features=128,
                num_shared_experts=0,
                backend="nvfp4",
                nvfp4_gate_scale="four_over_six" if name == "four_over_six" else "amax",
                device="cuda",
                autotune="off",
            )
        elif name == "mx_saved":
            from rtx.autotune.pingpong import experts

            # Gate/up saves require the legacy GLU. Match the retained output
            # and BF16 preactivation policy, keep the product in MXFP8.
            model = rtx.BalancedMoE(
                d,
                36,
                h,
                top_k=6,
                shared_hidden_features=h,
                num_shared_experts=0,
                config=experts(moe(x, d, h, None).config),
                backward_state="gate_up_bf16",
                save_expert_output=True,
                device="cuda",
                autotune="off",
            )
        else:
            model = moe(x, d, h, "gate")
        if name == "base":
            torch.nn.init.normal_(model.router.projection_weight, std=0.02)
        else:
            model.load_state_dict(models["base"].state_dict())
        if name != "stock":
            from rtx.routing import RoutingKernelConfig

            model.router.config = RoutingKernelConfig(
                qb_backend="native_warp",
                metadata_backend="cute",
                quota_cache_items=8,
                quota_early_exit=True,
                flat_row_backend="warp",
                flat_column_shards_forward=8,
                flat_column_shards_backward=8,
            )
            model.router._refresh_selection_spec()
        if name.startswith("bf16"):
            model.router.affinity_precision = name
            model.router._refresh_selection_spec()
        models[name] = model

        def grouped(x, model=model, name=name):
            from rtx._grouped_lowp import routed
            from rtx._nvfp4_moe import prepared as run_prepared

            args = (x, model.gate_up.weight, model.down.weight, model.router(x))
            if name == "dense":
                return run_prepared(*args, name).bfloat16()
            return routed(
                *args, "mxfp8" if name == "grouped_mx" else "nvfp4"
            ).bfloat16()

        call = torch.compile(
            grouped
            if name in ("grouped_mx", "legacy", "dense")
            or (not prepared and name == "nvfp4")
            else model,
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        )
        leaves = (x, *model.parameters())

        def step(call=call, leaves=leaves, name=name):
            y = call(x)
            outputs[name] = (y, *torch.autograd.grad(y, leaves, dy))

        graphs["train"][name] = graph(step)
        with torch.no_grad():
            graphs["forward"][name] = graph(lambda call=call: call(x))
            route = model.router(x)
            selected = route.inverse // route.expert_ids.shape[1]
            if name == "base":
                base = selected
            overlap[name] = (
                (selected[:, :, None] == base[:, None, :]).any(-1).float().mean().item()
            )
        metrics = {}
        for key, a, b in zip(
            ["y", "dx", *dict(model.named_parameters())],
            outputs[name],
            outputs["base"],
            strict=True,
        ):
            if not a.isfinite().all():
                raise RuntimeError((name, key))
            metrics[key] = (
                (a.float() - b.float()).norm() / b.float().norm().clamp_min(1.0e-12)
            ).item()
        errors[name] = metrics
        print(name, overlap[name], metrics["y"], metrics["dx"], flush=True)
    result = {
        "shape": [n, d, 36, 6, h],
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "seed": 604,
        "expert_overlap": overlap,
        "relative_l2": errors,
    }
    for phase, runs in graphs.items():
        result[phase] = measure(runs, 2, quick)
        print(phase, result[phase]["median_us"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--tokens", type=int, default=3072)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--prepared", action="store_true")
    args = p.parse_args()
    if args.tokens <= 0 or args.tokens % 768:
        p.error("Use complete 128-row expert tiles (positive multiple of 768 tokens)")
    # Seven schedules times training and inference specialize the same forward.
    with (
        torch._dynamo.config.patch(recompile_limit=24),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        report = run(args.tokens, args.quick, args.prepared)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
