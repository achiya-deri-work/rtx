"""Paired compiled projected attention and pre-norm block training on packed inputs."""

import argparse
import json
import time
from dataclasses import replace
from itertools import accumulate
from pathlib import Path

import torch
from torch import nn

import rtx
from benchmarks.profile_transformer_stack import PACKS
from benchmarks.review_training_paths import capture, pair
from rtx._qk_mxfp8_schedule import PLANS
from rtx.self_attention import MXFP8AttentionPlan, _plan_key

IDS = {plan.name: i for i, plan in enumerate(PLANS)}


def run(args):
    torch.manual_seed(8921)
    lengths = PACKS[args.pack]
    tokens = sum(lengths)
    width = args.width
    device = "cuda"
    x = torch.randn(tokens, width, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    phase = torch.randn(tokens, args.d // 2, device=device)
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device=device, dtype=torch.int32)
    batch = {"cu_seqlens": cu, "max_seqlen": max(lengths), "sin": phase.sin(), "cos": phase.cos()}
    attn = rtx.MXFP8SelfAttention(
        width, head_dim=args.d, num_kv_heads=args.kv, causal=args.causal, device=device
    )
    model = nn.ModuleDict({"attention": attn})
    if args.block:
        model["pre"] = nn.RMSNorm(width, device=device, eps=1.0e-5)
        model["mid"] = nn.RMSNorm(width, device=device, eps=1.0e-5)
        model["mlp"] = rtx.MXFP8MLP(width, width * 2, device=device, backward_state=args.state)
    leaves = (x, *model.parameters())
    signature = _plan_key(attn._arguments(x.view_as(x) if args.block else x, **batch), residual=x)[0]

    tuning = {}

    def arm(name, mlp):
        if args.block:
            from rtx._mlp_schedules import training_default

            cfg = training_default(tokens, width, width * 2, width)
            config = {
                "legacy": rtx.MXFP8MLPConfig(),
                "prepared": cfg,
                "reblock": replace(cfg, saved_reblock=True),
                "default": None,
            }[mlp]
            model["mlp"].config = config
        if name == "tuned":
            from rtx.autotune import tune_mxfp8_attention

            train = [lengths[::-1], sorted(lengths)]
            calibration = model["pre"](x).bfloat16() if args.block else x
            start = time.monotonic()
            plan = tune_mxfp8_attention(
                calibration,
                attn.q_proj.weight,
                attn.k_proj.weight,
                attn.v_proj.weight,
                attn.out_proj.weight,
                head_dim=args.d,
                causal=args.causal,
                qk_weight=attn.qk_weight,
                log_gain=attn.log_gain,
                residual=x,
                workload_samples=train,
                compile_options={},
                autotune_cache_dir=args.output.with_suffix(".cache"),
                tuning_policy=rtx.AutotunePolicy.preset("quick", max_seconds=120),
                **batch,
            )
            tuning.update(seconds=time.monotonic() - start, winner=plan.name, samples=train)
            print(tuning, flush=True)
            del calibration
        else:
            plan = MXFP8AttentionPlan(signature, IDS[name])

        def forward(x):
            a = model["pre"](x).bfloat16() if args.block else x
            y = attn(a, **batch, residual=x, plan=plan)
            if args.block:
                return y + model["mlp"](model["mid"](y).bfloat16())
            return y

        compiled = torch.compile(forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        return capture(lambda: compiled(x), leaves, dy)

    a, b = arm(args.base, args.mlp_a), arm(args.candidate, args.mlp_b)
    metadata = {
        **vars(args),
        "output": str(args.output),
        "case": args.pack,
        "lengths": lengths,
        "tuning": tuning,
        "torch": torch.__version__,
    }
    report = pair(a, b, metadata)
    args.output.write_text(json.dumps(report, allow_nan=False))
    if max(report["metadata"]["relative_l2"]) > 0.005:
        raise ArithmeticError("output or gradient relative L2 above 0.005")
    print("peak MiB", [round(r["peak_bytes"] / 2**20, 2) for r in report["metadata"]["arms"]], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", choices=IDS, default="combined_qkv")
    parser.add_argument("--candidate", choices=(*IDS, "tuned"), default="combined_cute")
    parser.add_argument("--pack", choices=PACKS, default="images")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--kv", type=int, default=8)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--block", action="store_true")
    parser.add_argument("--state", choices=("mxfp8", "recompute"), default="mxfp8")
    for arm in ("a", "b"):
        parser.add_argument(
            "--mlp-" + arm, choices=("legacy", "prepared", "reblock", "default"), default="default"
        )
    args = parser.parse_args()
    if args.state == "recompute" and "reblock" in (args.mlp_a, args.mlp_b):
        parser.error("reblock requires a saved product")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()
