"""Post-RoPE key centering experiments on the packed bidirectional checkpoints.

Run as a benchmark only. This uses RTX's square pack and backward conventions
directly and assumes validated, sink-free, 8-head self-attention inputs.
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from benchmarks.study_bidi_gradients import updates
from benchmarks.study_bidi_numerics import assign, attention, quantize, restore, score
from benchmarks.study_bidi_tail import large, restore_encoder
from benchmarks.train_byte_attention import examples, split_windows, step_policy
from benchmarks.train_decoder import _atomic_json, _sha256
from rtx._mxfp8_flash_attention import _backward
from rtx._qk_mxfp8_pv import mx_pv_forward, pack_mx_pv_value
from rtx.kernels.qk_mxfp8_ds import _square_mx, _square_row_scales


@triton.jit
def _means(X, CU, Y, STRIDE: tl.constexpr, WIDTH: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    slot = tl.program_id(1)
    start = tl.load(CU + slot)
    end = tl.load(CU + slot + 1)
    col = tl.program_id(0) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0.0, tl.float32)
    for base in range(start, end, M):
        t = base + tl.arange(0, M)
        acc += tl.load(X + t[:, None] * STRIDE + col[None, :], t[:, None] < end, 0.0).to(tl.float32)
    tl.store(Y + slot * WIDTH + col, tl.sum(acc, 0) / tl.maximum(1, end - start))


def means(k, cu):
    _, h, d = k.shape
    assert k.stride(1) == d and k.stride(2) == 1 and d % 32 == 0
    result = k.new_empty((len(cu) - 1, h, d), dtype=torch.float32)
    _means[(h * d // 32, len(cu) - 1)](k, cu, result, k.stride(0), h * d, 128, 32)
    return result


@triton.jit
def _center(
    X,
    CU,
    MU,
    OUT,
    CODES,
    STRIDE: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    STATIC: tl.constexpr,
):
    tile, head, slot = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(CU + slot) + tile * M
    end = tl.load(CU + slot + 1)
    if start >= end:
        return
    t = start + tl.arange(0, M)
    d = tl.arange(0, D)
    mu = tl.load(MU + ((0 if STATIC else slot) * H + head) * D + d)
    valid = t[:, None] < end
    values = tl.load(X + t[:, None] * STRIDE + head * D + d[None, :], valid, 0.0)
    # Invalid tail lanes must remain zero even for large channel offsets.
    shifted = tl.where(valid, values.to(tl.float32) - mu[None, :], 0.0)
    rows = t * H + head
    if CODES is not None:
        data, codes = _square_mx(shifted, M, D)
        groups = tl.arange(0, D // 32)
        tl.store(CODES + rows[:, None] * (D // 32) + groups[None, :], _square_row_scales(codes, M, D), valid)
        tl.store(OUT + rows[:, None] * D + d[None, :], data, valid)
    else:
        tl.store(OUT + rows[:, None] * D + d[None, :], shifted, valid)


def center(x, cu, bound, mu, *, pack=True):
    t, h, d = x.shape
    assert x.stride(1) == d and x.stride(2) == 1 and d == 64
    assert mu.shape in ((1, h, d), (len(cu) - 1, h, d)) and mu.is_contiguous() and mu.dtype == torch.float32
    y = x.new_empty(x.shape, dtype=torch.float8_e4m3fn if pack else x.dtype)
    codes = x.new_empty((t, h, d // 32), dtype=torch.uint8) if pack else None
    _center[(triton.cdiv(bound, 64), h, len(cu) - 1)](
        x, cu, mu, y, codes, x.stride(0), h, d, 64, len(mu) == 1
    )
    return y, codes


class _Centered(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu, bound, mu, project):
        qm, qs = pack_mx_pv_value(q, cu, bound)
        km, ks = center(k, cu, bound, mu)
        vm, vs = pack_mx_pv_value(v, cu, bound)
        qb, kb, vb = (t.view(torch.uint8) for t in (qm, km, vm))
        scale = q.shape[-1] ** -0.5
        out, maximum, inv = mx_pv_forward(
            qb, qs, kb, ks, v, cu, cu, bound, bound, scale, packed_v=(vm, vs), causal=False, paired=True
        )
        ctx.save_for_backward(out, maximum, inv, cu, cu, qb, qs, kb, ks, vb, vs)
        ctx.options = bound, bound, False, scale
        ctx.project = project
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        dq, dk, dv = _backward(dout, *ctx.saved_tensors, *ctx.options)
        if ctx.project:
            # Explicit derivative of K - mean(K). The detached alternative
            # assumes sum(dS) vanishes even for the rounded backward.
            cu = ctx.saved_tensors[3]
            dk, _ = center(dk, cu, ctx.options[0], means(dk, cu), pack=False)
        return dq.bfloat16(), dk, dv, None, None, None, None


@dataclass
class Policy:
    mode: str
    fixed: torch.Tensor | None = None
    project: bool = False

    def __call__(self, q, k, v, cu, bound):
        if self.mode == "control":
            return attention("panels", q, k, v, cu, bound)
        mu = self.fixed if self.fixed is not None else means(k, cu)
        if self.mode == "k":
            data, codes = center(k, cu, bound, mu)
            scale = (codes.int() << 23).view(torch.float32)
            decoded = (data.float().unflatten(-1, (-1, 32)) * scale[..., None]).flatten(-2)
            return attention("bf16", q, decoded.bfloat16(), v, cu, bound)
        if self.mode == "dense":
            shifted, _ = center(k, cu, bound, mu, pack=False)
            return attention("bf16", q, shifted, v, cu, bound)
        if self.mode != "mx" or (self.project and self.fixed is not None):
            raise ValueError(self.mode)
        return _Centered.apply(q, k, v, cu, bound, mu, self.project)


@torch.no_grad()
def calibrate(model, meta, corpus, encoder, count=16):
    """Use the final training packs. Scoring does not read or update running statistics."""
    data = np.load(corpus, mmap_mode="r")
    steps = meta["steps"]
    reserve = large.HOLDOUT + large.VAL + 2 if encoder else 160
    train_indices, _ = split_windows(data, meta["tokens"], steps, reserve, meta["seed"])
    history = [[] for _ in model.blocks]

    def capture(layer):
        def collect(q, k, v, cu, bound):
            history[layer].append(k.mean(0, keepdim=True, dtype=torch.float32))
            return attention("panels", q, k, v, cu, bound)

        return collect

    assign(model, [capture(i) for i in range(len(history))])
    for i in range(steps - count, steps):
        start = train_indices[i]
        batch = examples(
            data[start : start + meta["tokens"]],
            meta["bound"],
            mlm=True,
            seed=meta["seed"] + i + 1,
            rate=step_policy(i + 1, steps, meta["lr"])[1],
        )
        ids, _, pos, cu = (t.cuda() for t in batch)
        model(ids, pos, cu)
    assign(model, "panels")
    stacked = torch.stack([torch.stack(layer) for layer in history])
    fixed = stacked.mean(1)
    ema = stacked[:, 0].clone()
    for batch in stacked.unbind(1)[1:]:
        ema.lerp_(batch, 0.1)
    return fixed, ema


def policies(fixed, ema):
    return {
        "bf16": "bf16",
        "panels": Policy("control"),
        "sequence": Policy("mx"),
        "project": Policy("mx", project=True),
        "static": [Policy("mx", mu) for mu in fixed],
        "ema": [Policy("mx", mu) for mu in ema],
        "k": "k",
        "k_sequence": Policy("k"),
        "k_static": [Policy("k", mu) for mu in fixed],
        "bf16_sequence": Policy("dense"),
        "tail_3": ["panels"] * (len(fixed) - 3) + ["bf16"] * 3,
        "sequence_tail_3": [Policy("mx")] * (len(fixed) - 3) + ["bf16"] * 3,
    }


def layer_errors(q, k, fixed):
    """K-only rounding. Discard additive row shifts before measuring logit error."""
    q, k = q.transpose(0, 1).float(), k.transpose(0, 1).float()
    # Sample queries across the sequence, but use every key.
    q = q[:, :: triton.cdiv(q.size(1), 128)]
    logits = (q @ k.mT) * (q.size(-1) ** -0.5)
    p = logits.softmax(-1)
    energy = k.square().sum()
    rows = []
    for keys in (k, k - k.mean(1, keepdim=True), k - fixed.transpose(0, 1)):
        residual = quantize(keys) - keys
        shift = (q @ residual.mT) * (q.size(-1) ** -0.5)
        new_p = (logits + shift).softmax(-1)
        rows.append(
            torch.stack(
                (
                    keys.square().sum() / energy,
                    residual.square().mean().sqrt(),
                    (shift - shift.mean(-1, keepdim=True)).square().mean().sqrt(),
                    (p - new_p).abs().sum(-1).mean() * 0.5,
                )
            )
        )
    return torch.stack(rows)


@torch.no_grad()
def diagnose(model, batches, fixed, arm):
    records = []
    for index, targets in ((128, (1024, 4096)), (132, (2048,)), (141, (512,))):
        spans = [(i, j) for i, j in itertools.pairwise(batches[index][-1].tolist()) if j - i >= 512]
        selected = [min(spans, key=lambda span: abs(span[1] - span[0] - n)) for n in targets]

        def inspect(layer, selected=selected, index=index):
            def run(q, k, v, offsets, bound):
                for i, j in selected:
                    records.append((index, i, j - i, layer, layer_errors(q[i:j], k[i:j], fixed[layer])))
                return attention(arm, q, k, v, offsets, bound)

            return run

        assign(model, [inspect(i) for i in range(len(model.blocks))])
        ids, _, pos, cu = (t.cuda() for t in batches[index])
        model(ids, pos, cu)
    assign(model, arm)
    values = torch.stack([row[-1] for row in records]).tolist()
    return {
        "metrics": ["energy_ratio", "k_rmse", "logit_rmse", "softmax_total_variation"],
        "arms": ["original", "sequence", "static"],
        "rows": [
            {"index": i, "start": start, "length": length, "layer": layer, "metrics": value}
            for (i, start, length, layer, _), value in zip(records, values, strict=True)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--windows", type=int, default=128)
    parser.add_argument("--start", type=int, default=0, help="first encoder holdout window")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--encoder", action="store_true")
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    limit = large.HOLDOUT if args.encoder else 128
    if not 1 <= args.windows <= limit or not 0 <= args.updates <= 16:
        parser.error("invalid range")
    if not 0 <= args.start <= limit - args.windows or (args.start and not args.encoder):
        parser.error("start must stay inside the encoder holdout")
    if args.encoder and (args.updates or args.local):
        parser.error("large checkpoint is forward only")
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.encoder:
            model, state, batches = restore_encoder(args.checkpoint, args.corpus, args.start + args.windows)
            batches = batches[args.start :]
            meta = state["config"]
        else:
            model, state, batches = restore(args.checkpoint, args.corpus)
            meta = state["meta"]
        fixed, ema = calibrate(model, meta, args.corpus, args.encoder)
        choices = policies(fixed, ema)
        report = {
            "meta": meta,
            "parent": meta["arm"] if args.encoder else state["arm"],
            "checkpoint": _sha256(args.checkpoint),
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(),
            "windows": args.windows,
            "start": args.start,
            "scores": {},
            "calibration": {"training_packs": 16, "ema_decay": 0.9},
        }
        if args.local:
            report["local"] = diagnose(model, batches, fixed, state["arm"])
            _atomic_json(args.output, report)
        default = ["bf16", "panels", "sequence", "static", "ema"]
        if not args.encoder:
            default += ["k", "k_sequence", "k_static", "bf16_sequence", "sequence_tail_3"]
        for name in args.arms or default:
            if name not in choices:
                parser.error(f"unknown arm {name}")
            if args.encoder and name not in (
                "bf16",
                "panels",
                "sequence",
                "static",
                "ema",
                "k_sequence",
                "k_static",
                "bf16_sequence",
                "sequence_tail_3",
            ):
                parser.error("unsupported encoder mode")
            assign(model, choices[name])
            result = score(model, batches[: args.windows])
            print(name, result["bits"], result["accuracy"], flush=True)
            report["scores"][name] = result
            _atomic_json(args.output, report)
        if args.updates:
            selected = {k: choices[k] for k in ("panels", "sequence", "project", "static", "ema")}
            report["updates"] = updates(model, state, batches[128 : 128 + args.updates], selected)
            _atomic_json(args.output, report)


if __name__ == "__main__":
    main()
