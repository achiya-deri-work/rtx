"""Matched byte LM pilots with projection-only and combined SiTU precision arms."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rtx.experimental_eden_projection import eden_projection
from rtx.fp8 import mxfp8_linear

from .train_dense_situ import make_training_step


class Prenorm(nn.Module):
    """Derf and DyT use scalar alpha and per-channel output affine."""

    def __init__(self, base, kind):
        super().__init__()
        self.weight = base.weight
        self.kind = kind
        if kind in ("derf", "dyt"):
            self.alpha = nn.Parameter(torch.full((), 0.5, device=self.weight.device))
            self.bias = nn.Parameter(torch.zeros_like(self.weight))
        if kind == "derf":
            self.shift = nn.Parameter(torch.zeros((), device=self.weight.device))

    def forward(self, x):
        y = x.float()
        if self.kind == "tanhnorm":
            r = y.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()
            return (y * (torch.tanh(r) / r) * self.weight.float()).to(x.dtype)
        if self.kind == "affine":
            return (y * self.weight.float()).to(x.dtype)
        if self.kind == "derf":
            z = torch.erf(y * self.alpha + self.shift)
        else:
            z = torch.tanh(y * self.alpha)
        return (z * self.weight.float() + self.bias.float()).to(x.dtype)


class SinkAttention(nn.Module):
    """One zero key and value visible at every position with causal masking."""

    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, x):

        from rtx.models.decoder import _apply_rope

        a = self.source
        b, t, d = x.shape
        q, k, v = (
            a.qkv_proj(x)
            .reshape(b, t, 3, a.num_heads, a.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        if a.qk_norm is not None:
            q, k = a.qk_norm(q, k)
        c, s = a.rope.values(t)
        q, k = _apply_rope(q, c, s), _apply_rope(k, c, s)
        q, k, v = (nn.functional.pad(z, (0, 0, 1, 0)) for z in (q, k, v))
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return a.out_proj(y[:, :, 1:].transpose(1, 2).reshape(b, t, d))


class StackSiTU(nn.Module):
    def __init__(self, source, mode):
        super().__init__()
        from rtx.experimental_situ_eden import SiTUSchedule

        self.source = source
        self.mode = mode
        self.schedule = SiTUSchedule(
            batch_draws=True,
            joint_round=True,
            pack_scales=True,
            joint_dy=True,
            joint_peaks=True,
            gate_path="tma",
            gate_stripe=True,
            gate_staged=True,
            linear_pack=True,
            adjoint_path="paired",
            down_dw_tile="64x128",
            z_tile="32x16",
            down_tile="16x16",
            gu_tile="16x16",
            x_tile="32x16",
        )

    def forward(self, x):
        from rtx.experimental_mxfp8_glu import saved_situ
        from rtx.experimental_situ_eden import situ_eden

        if self.mode == "bf16":
            return self.source(x)
        gu, w = self.source.gate_up_proj.weight, self.source.down_proj.weight
        if self.mode == "mx":
            return saved_situ(x.view(-1, x.shape[-1]), gu, w).view_as(x)
        return situ_eden(x, gu, w, schedule=self.schedule, rotation_size=16)


class Projection(nn.Module):
    def __init__(self, layer, mode, stack=False, compact_o=False, tokens=8192):

        super().__init__()
        self.weight = layer.weight
        self.stack = stack
        self.compact_o = compact_o
        if stack and mode == "mx":
            from rtx.fp8 import MXFP8Problem

            from .tune_eden_projection import schedules

            self.f, self.b = schedules(1, MXFP8Problem(tokens, *layer.weight.shape))
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        if self.mode == "bf16":
            return nn.functional.linear(x, self.weight)
        if self.stack:
            if self.mode == "mx":
                return mxfp8_linear(
                    x,
                    self.weight,
                    autotune=False,
                    dynamic_config=self.f,
                    backward_config=self.b,
                )
            return eden_projection(
                x,
                self.weight,
                packing=self.mode,
                joint_dy=True,
                k128=True,
                dw_tile="64x128" if self.compact_o else "",
                join=self.compact_o,
                fused_peaks=self.compact_o,
            )
        if self.mode == "mx":
            return mxfp8_linear(x, self.weight, autotune=False)
        return eden_projection(x, self.weight, packing=self.mode)


class HiddenMuon:
    """FP32 masters, separate Q, K, V, gate and up matrices, shared clip."""

    def __init__(self, model, masters):
        self.slices = []
        self.banks = []
        adam = []
        for (name, _), master in zip(model.named_parameters(), masters, strict=True):
            if name.endswith((".mlp.gate_up", ".mlp.down")):
                self.banks.append(
                    (master, torch.zeros_like(master), name.endswith(".gate_up"))
                )
                continue
            if not name.startswith("layers.") or master.ndim != 2 or ".router." in name:
                adam.append(master)
                continue
            pieces = (
                3
                if name.endswith("qkv_proj.weight")
                else 2
                if name.endswith(("gate_up_proj.weight", ".mlp.shared_gate_up"))
                else 1
            )
            views = [v.requires_grad_() for v in master.detach().chunk(pieces)]
            self.slices.append((master, views))
        self.muon = torch.optim.Muon(
            [v for _, views in self.slices for v in views],
            lr=3e-4,
            adjust_lr_fn="match_rms_adamw",
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=0.1,
        )
        self.adam = torch.optim.AdamW(
            adam, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=True
        )

    def step(self):
        for master, views in self.slices:
            for v, g in zip(views, master.grad.chunk(len(views)), strict=True):
                v.grad = g.detach()
        if self.banks:
            from .eden_sparse import expert_step

            for bank in self.banks:
                expert_step(*bank)
        self.muon.step()
        self.adam.step()


def run(args, seed, ids):
    projections = []
    mlps = []
    mlp_mode = args.mlp_precision or args.projections

    def configure(model):
        for layer in model.layers:
            if args.sparse:
                from .eden_sparse import SparseSiTU

                layer.mlp = SparseSiTU(
                    layer.mlp.source,
                    mlp_mode,
                    tokens=args.batch * args.seq,
                    **getattr(args, "bank", {}),
                )
                mlps.append(layer.mlp)
            elif args.stack:
                layer.mlp = StackSiTU(layer.mlp.source, mlp_mode)
                mlps.append(layer.mlp)
            if args.prenorm != "rms":
                layer.input_layernorm = Prenorm(layer.input_layernorm, args.prenorm)
                layer.pre_feedforward_layernorm = Prenorm(
                    layer.pre_feedforward_layernorm, args.prenorm
                )
            attn = layer.self_attn
            if args.no_qk:
                attn.qk_norm = None
            if args.sink:
                layer.self_attn = SinkAttention(attn)
            for key in ("qkv_proj", "out_proj"):
                op = Projection(
                    getattr(attn, key),
                    args.projections,
                    args.stack,
                    compact_o=args.compact_o and key == "out_proj",
                    tokens=args.batch * args.seq,
                )
                setattr(attn, key, op)
                projections.append(op)

    step, model, forward, meta = make_training_step(
        args,
        seed,
        ids,
        configure=configure,
        optimizer_factory=HiddenMuon if args.muon else None,
        grad_clip=args.grad_clip,
    )
    meta.update(
        projections=args.projections,
        width=args.expert_width,
        mlp=("mx_situ" if args.projections == "mx" else "eden_situ")
        if args.stack
        else "bf16_situ",
        stack=args.stack,
        optimizer="Muon+AdamW" if args.muon else "AdamW",
        prenorm=args.prenorm,
        qk_norm=not args.no_qk,
        sink=args.sink,
    )

    if hasattr(args, "architecture"):
        from dataclasses import asdict

        meta["architecture"] = args.architecture
        meta["model_spec"] = args.model_spec
        meta["recipe_id"] = args.recipe_id
        meta["mlp"] = {"bf16": "bf16_situ", "fixed": "eden_situ", "mx": "mx_situ"}[
            mlp_mode
        ]
        meta["active_params"] = (
            meta["params"]
            - args.depth
            * 3
            * args.expert_width
            * (args.bank["count"] - args.bank.get("top_k", 4))
            * args.bank["hidden"]
            if args.sparse
            else meta["params"]
        )
        if not args.sparse:
            meta["nv_dense_schedule"] = asdict(mlps[0].schedule)
    if args.sparse:
        meta["experts"] = mlps[0].metadata()
        meta["mlp"] = {
            "mx": "mx_sparse_situ",
            "fixed": "eden_sparse_situ",
            "bf16": "bf16_sparse_situ",
        }[mlp_mode]
    if args.sparse or hasattr(args, "architecture"):
        meta["optim_recipe"] = {
            "lr": 3e-4,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "clip": args.grad_clip,
            "muon": (
                "logical_qkv_o_shared_routed_ns5_nesterov_0.95_match_rms_adamw"
                if args.sparse
                else "logical_qkv_o_gate_up_down_ns5_nesterov_0.95_match_rms_adamw"
            )
            if args.muon
            else None,
        }

    if args.compact_o:
        meta["out_proj_schedule"] = {
            "dw_tile": "64x128",
            "join": True,
            "fused_peaks": True,
            "k128": True,
            "joint_dy": True,
        }

    @torch.no_grad()
    def evaluate(s, losses, norms, elapsed):
        model.eval()
        row = {"step": s}
        if losses:
            g = torch.stack(norms)
            row.update(
                train_loss=float(torch.stack(losses).mean()),
                grad_norm_mean=float(g.mean()),
                grad_norm_max=float(g.max()),
                clipped=int((g > args.grad_clip).sum())
                if args.grad_clip is not None
                else 0,
                peak_allocated=torch.cuda.max_memory_allocated(),
            )
            if args.grad_clip != 1.0:
                row["above_one"] = int((g > 1).sum())
                row["mean_clip_scale"] = (
                    float((args.grad_clip / (g + 1e-6)).clamp_max(1).mean())
                    if args.grad_clip is not None
                    else 1.0
                )
            if elapsed:
                row["tokens_per_second"] = len(losses) * args.batch * args.seq / elapsed
        if args.stack and s == args.steps:
            # Probe only the final native held-out evaluation, outside training.
            stats = {"qkv": [], "out": []}

            def probe(name):
                def hook(module, inputs):
                    x = inputs[0].abs()
                    stats[name].append(
                        torch.stack(
                            (
                                x.amax().double(),
                                (x > 14).sum(),
                                (x > 21).sum(),
                                x.new_tensor(x.numel(), dtype=torch.float64),
                            )
                        )
                    )

                return hook

            handles = [
                op.register_forward_pre_hook(probe("out" if i % 2 else "qkv"))
                for i, op in enumerate(projections)
            ]
        for key, mode in (("native", args.projections), ("common", "bf16")):
            for op in projections:
                op.mode = mode
            for op in mlps:
                op.mode = mlp_mode if key == "native" else "bf16"
            loss, acc = torch.stack(
                [torch.stack(forward(t)) for t in ids[args.steps :]]
            ).mean(0)
            row[key] = {"loss": float(loss), "accuracy": float(acc)}
            if args.stack and s == args.steps and key == "native":
                for handle in handles:
                    handle.remove()
                for name, entries in stats.items():
                    a = torch.stack(entries)
                    row[name + "_range"] = {
                        "amax": a[:, 0].amax().item(),
                        "over14": int(a[:, 1].sum()),
                        "over21": int(a[:, 2].sum()),
                        "elements": int(a[:, 3].sum()),
                    }
        for op in projections:
            op.mode = args.projections
        for op in mlps:
            op.mode = mlp_mode
        if getattr(args, "probe_expert_ranges", False):
            # Outside timing, count 16x16 tiles whose unclamped scale
            # would lie outside normal E4M3 with a 2^-10 multiplier.
            row["bank_ranges"] = {}
            for name in ("gate", "up", "down"):
                peaks = []
                for op in mlps:
                    weight = (
                        op.down
                        if name == "down"
                        else op.gate_up.chunk(2, dim=1)[int(name == "up")]
                    )
                    peaks.append(
                        weight.unflatten(1, (-1, 16))
                        .unflatten(-1, (-1, 16))
                        .abs()
                        .amax((2, 4))
                        .flatten()
                    )
                maxima = torch.cat(peaks).float()
                row["bank_ranges"][name] = {
                    "tiles": maxima.numel(),
                    "max": float(maxima.max()),
                    "above4": int((maxima > 1.75).sum()),
                    "above6": int((maxima > 2.625).sum()),
                    "below4": int((maxima < 4 / 65536).sum()),
                    "below6": int((maxima < 6 / 65536).sum()),
                }
        row["peak_weight"] = float(
            torch.stack([op.weight.abs().amax() for op in projections]).max()
        )
        model.train()
        meta["records"].append(row)
        print(args.projections, seed, row, flush=True)
        label = (
            args.prenorm
            + ("-noqk" if args.no_qk else "")
            + ("-sink" if args.sink else "")
        )
        folder = args.output if label == "rms" else args.output / label
        folder.mkdir(exist_ok=True)
        path = folder / f"{args.projections}-{seed}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
        tmp.replace(path)

    if hasattr(args, "architecture"):
        print(
            "SUITE",
            args.architecture,
            meta["params"],
            meta["active_params"],
            flush=True,
        )
    evaluate(0, [], [], None)
    for first in range(0, args.steps, 100):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        losses, norms = [], []
        end = min(args.steps, first + 100)
        for i in range(first, end):
            loss, norm = step(ids[i])
            losses.append(loss)
            norms.append(norm)
        torch.cuda.synchronize()
        evaluate(end, losses, norms, time.perf_counter() - start if first else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("projections", choices=("mx", "joint", "fixed", "bf16"))
    p.add_argument("--width", dest="expert_width", type=int, default=768)
    p.add_argument(
        "--prenorm", choices=("rms", "affine", "tanhnorm", "derf", "dyt"), default="rms"
    )
    p.add_argument("--no-qk", action="store_true")
    p.add_argument("--sink", action="store_true")
    p.add_argument("--muon", action="store_true")
    p.add_argument("--grad-clip", choices=("1", "4", "none"), default="1")
    p.add_argument("--stack", action="store_true")
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--mlp-precision", choices=("mx", "fixed"))
    p.add_argument("--compact-o", action="store_true")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seeds", nargs="+", type=int, default=[711, 712, 713])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument(
        "--tokens", default="training_data/tinystories-train-00000.byte_tokens.npy"
    )
    p.set_defaults(mode="bf16", plans=None, expert_plan=None, experts=False)
    a = p.parse_args()
    if a.grad_clip != "1":
        if not a.sparse:
            p.error("The clip study requires --sparse")
        a.output = a.output / ("clip_" + a.grad_clip)
    a.grad_clip = None if a.grad_clip == "none" else float(a.grad_clip)
    if a.sparse and not a.stack:
        p.error("--sparse requires --stack")
    if a.mlp_precision:
        if not a.sparse:
            p.error("--mlp-precision is a sparse factorial control")
        a.output = a.output / ("mlp_" + a.mlp_precision)
    if a.compact_o:
        if not a.stack or a.projections != "fixed":
            p.error("--compact-o requires --stack with fixed NVFP4")
        a.output = a.output / "compact_o"
    if a.stack:
        if (
            (
                a.projections not in ("mx", "fixed")
                and not (a.sparse and a.projections == "bf16" and not a.mlp_precision)
            )
            or a.expert_width != 768
            or a.batch * a.seq != 8192
        ):
            p.error(
                "Use MX or fixed projections at 8192x768, or BF16 throughout the sparse stack"
            )
        a.output = a.output / ("sparse" if a.sparse else "stack")
    if a.muon:
        a.output = a.output / "muon"
    a.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    data = np.load(a.tokens, mmap_mode="r")
    length = a.batch * (a.seq + 1)
    if (a.steps + 16) * length > len(data) or min(
        a.batch, a.steps, a.seq, a.expert_width
    ) < 1:
        p.error("Expected positive dimensions and disjoint held-out tokens")
    tokens = np.concatenate([data[: a.steps * length], data[-16 * length :]])
    ids = torch.as_tensor(tokens.astype(np.int64), device="cuda").view(
        -1, a.batch, a.seq + 1
    )
    for seed in a.seeds:
        run(a, seed, ids)


if __name__ == "__main__":
    main()
