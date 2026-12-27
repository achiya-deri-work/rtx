"""Matched step comparisons on the 303M sparse encoder."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import build, compiled, load, measure
from benchmarks.sparse_update import configure_study
from benchmarks.train_sparse_mlm import (
    QKV_MODES,
    SWIGLU_PACKS,
    configure_qkv,
    configure_swiglu_pack,
)

ARMS = (
    "reference",
    "columns",
    "scales",
    "dot",
    "fused",
    "wide",
    "compact",
    "saved_dot",
)


def make(
    state,
    batch,
    arm,
    precision,
    *,
    attention="bf16",
    qkv="bf16",
    warp_norm=False,
    outer_scales="current",
    swiglu_pack="separate",
    weight_pack="forward",
    rms_pack=False,
    fast_backward=False,
    bf16_residual_grad=False,
):
    model = build(state, precision, attention=attention)
    configure_qkv(model, qkv, warp_norm=warp_norm)
    configure_swiglu_pack(model, swiglu_pack)
    if arm == "saved_dot":
        if precision != "mxfp8":
            raise ValueError("Saved output contrast requires MXFP8")
        for b in model.blocks:
            b.cfg = replace(b.cfg, fuse_saved_route=True)
        arm = "wide"
    cls = configure_study(
        model,
        arm,
        outer_scales=outer_scales,
        weight_pack=weight_pack,
        rms_pack=rms_pack,
        fast_backward=fast_backward,
        bf16_residual_grad=bf16_residual_grad,
    )
    trainer = cls(compiled(model))
    trainer.capture(batch)
    trainer.prepare_update()
    trainer.reset_optimizer()
    return trainer


def run(args):
    if args.repeats < 1:
        raise ValueError("Expected at least one replay per sample")
    expected = "swiglu" if args.precision == "nvfp4" else args.precision
    state, batches = load(args, 8, expected_arm=expected)
    a, b = [
        make(
            state,
            batches[-1],
            arm,
            args.precision,
            attention=args.attention,
            qkv=qkv,
            warp_norm=bool(warp),
            outer_scales=scales,
            swiglu_pack=pack,
            weight_pack=wp,
            rms_pack=bool(rms),
            fast_backward=bool(fast),
            bf16_residual_grad=bool(bf),
        )
        for arm, scales, pack, wp, rms, fast, bf, qkv, warp in zip(
            args.arms,
            args.outer_scales,
            args.swiglu_pack,
            args.weight_pack,
            args.rms_pack,
            args.fast_backward,
            args.bf16_residual_grad,
            args.qkv,
            args.warp_norm,
            strict=True,
        )
    ]
    checks = []
    repeats = []
    for batch in batches:
        la = a.replay(batch)[0].item()
        lb = b.replay(batch)[0].item()
        norm = sum(p.grad.float().square().sum() for p in a.params)
        delta = sum(
            (p.grad.float() - q.grad.float()).square().sum()
            for p, q in zip(a.params, b.params, strict=True)
        )
        checks.append([la, lb, float((delta / norm).sqrt())])
        if args.check_replays:
            control = []
            for trainer in (a, b):
                grads = [p.grad.clone() for p in trainer.params]
                loss = trainer.replay(batch)[0].item()
                delta = sum(
                    (p.grad.float() - g.float()).square().sum()
                    for p, g in zip(trainer.params, grads, strict=True)
                )
                norm = sum(g.float().square().sum() for g in grads)
                control.append([loss, float((delta / norm).sqrt())])
                del grads
            repeats.append(control)
    print("checks", checks)

    def step(t):
        next(iter(t.graphs.values()))[0].replay()
        t.update_graph.replay()

    report = measure(
        partial(step, a),
        partial(step, b),
        metadata={
            "arms": args.arms,
            "precision": args.precision,
            "outer_scales": args.outer_scales,
            "swiglu_pack": args.swiglu_pack,
            "weight_pack": args.weight_pack,
            "rms_pack": args.rms_pack,
            "fast_backward": args.fast_backward,
            "bf16_residual_grad": args.bf16_residual_grad,
            "attention": args.attention,
            "qkv": args.qkv,
            "warp_norm": args.warp_norm,
            "lr": 0,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
        },
        repeats=args.repeats,
    )
    for trainer in (a, b):
        if getattr(trainer, "outer", None) is not None:
            trainer.outer.check()
    report["checks"] = checks
    if args.check_replays:
        report["within_arm"] = repeats
    print(report["summary"])
    args.output.write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    p.add_argument("--precision", choices=("bf16", "mxfp8", "nvfp4"), default="nvfp4")
    p.add_argument("--qkv", choices=QKV_MODES, nargs=2, default=["bf16"] * 2)
    p.add_argument("--attention", choices=("bf16", "mxfp8"), default="bf16")
    p.add_argument(
        "--outer-scales",
        choices=("current", "hybrid"),
        nargs=2,
        default=["current", "current"],
    )
    p.add_argument(
        "--swiglu-pack",
        nargs=2,
        choices=SWIGLU_PACKS,
        default=["separate", "separate"],
    )
    p.add_argument(
        "--weight-pack",
        choices=("forward", "writeback"),
        nargs=2,
        default=["forward", "forward"],
    )
    for name in (
        "--warp-norm",
        "--rms-pack",
        "--fast-backward",
        "--bf16-residual-grad",
    ):
        p.add_argument(name, type=int, choices=(0, 1), nargs=2, default=[0, 0])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument(
        "--check-replays",
        action="store_true",
        help="Compare same-graph gradient variation on the check batches",
    )
    p.add_argument("--arms", choices=ARMS, nargs=2, required=True)
    p.add_argument("--output", type=Path, required=True)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        torch._dynamo.config.patch(recompile_limit=24),
    ):
        run(p.parse_args())
