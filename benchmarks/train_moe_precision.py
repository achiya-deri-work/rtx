"""Paired FineWeb byte MLM screen. One contiguous document window per routing pool."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rtx
from benchmarks.train_byte_attention import IGNORE, MASK, SEP, examples, step_policy
from benchmarks.train_moe_convergence import Trainer, digest
from rtx.autotune.pingpong import experts
from rtx.moe import DEFAULT_MOE_CONFIG
from rtx.routing import RoutingKernelConfig

TOKENS, D, H, E, K, DEPTH = 3072, 384, 128, 36, 6, 3


class Block(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.pre = nn.RMSNorm(D, eps=1e-5)
        self.mid = nn.RMSNorm(D, eps=1e-5)
        self.qkv = nn.Linear(D, 3 * D, bias=False, dtype=torch.bfloat16)
        self.out = nn.Linear(D, D, bias=False, dtype=torch.bfloat16)
        router = RoutingKernelConfig(
            qb_backend="native_warp",
            metadata_backend="cute",
            quota_cache_items=8,
            quota_early_exit=True,
            flat_row_backend="warp",
            flat_column_shards_forward=8,
            flat_column_shards_backward=8,
        )
        p = DEFAULT_MOE_CONFIG.prepared
        cfg = experts(
            replace(
                DEFAULT_MOE_CONFIG,
                prepared=replace(
                    p,
                    recompute=replace(p.recompute, glu_grad_store="exchange"),
                    backward_preparation="joint",
                    input_preparation="quantize_once",
                ),
            ),
            gate=True,
        )
        fp4 = arm.startswith("nvfp4")
        self.ffn = rtx.BalancedMoE(
            D,
            E,
            H,
            top_k=K,
            shared_hidden_features=256,
            backend="nvfp4" if fp4 else "mxfp8",
            config=None if fp4 else cfg,
            nvfp4_gate_scale="four_over_six" if arm == "nvfp4_46" else "amax",
            autotune="off",
            router_options={
                "config": router,
                "affinity_precision": "bf16_fp32"
                if arm in ("mixed", "nvfp4_mixed")
                else "fp32",
            },
        )
        nn.init.normal_(self.ffn.router.projection_weight, std=0.01)
        nn.init.trunc_normal_(self.qkv.weight, std=0.02, a=-0.04, b=0.04)
        for module in (self.out, self.ffn.down, self.ffn.shared_down):
            for p in module.parameters():
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * DEPTH))

    def forward(self, x, sin, cos):
        q, k, v = (
            self.qkv(self.pre(x.float()).bfloat16())
            .view(-1, 512, 3, 6, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )

        def rotate(t):
            a, b = F.rms_norm(t.float(), (64,), eps=1e-5).chunk(2, -1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).bfloat16()

        a = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        x = x + self.out(a.transpose(1, 2).reshape(TOKENS, D))
        return x + self.ffn(self.mid(x.float()).bfloat16())


class Encoder(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.embed = nn.Embedding(MASK + 1, D)
        nn.init.trunc_normal_(self.embed.weight, std=0.02, a=-0.04, b=0.04)
        angle = torch.outer(torch.arange(512), 10000.0 ** (-torch.arange(32) / 32))
        self.register_buffer("sin", angle.sin())
        self.register_buffer("cos", angle.cos())
        self.blocks = nn.ModuleList(Block(arm) for _ in range(DEPTH))
        self.norm = nn.RMSNorm(D, eps=1e-5)

    def forward(self, ids, pos, cu):
        x = self.embed(ids).bfloat16()
        for layer in self.blocks:
            x = layer(x, self.sin, self.cos)
        return F.linear(
            self.norm(x.float()).bfloat16(), self.embed.weight[:MASK].bfloat16()
        ).float()


def windows(data, steps, count, seed, *, tokens=TOKENS):
    # Reserve a disjoint validation suffix at a document boundary.
    boundary = len(data) - 2_000_000
    while data[boundary - 1] != SEP:
        boundary -= 1

    def sample(pool, offset, needed, random):
        for index in np.random.default_rng(random).permutation(len(pool) // tokens):
            start = offset + int(index) * tokens
            if SEP not in data[start : start + tokens]:
                yield start
                needed -= 1
                if needed == 0:
                    return
        raise ValueError("Insufficient intact document windows")

    return list(sample(data[:boundary], 0, steps, seed)), list(
        sample(data[boundary:], boundary, count, 524)
    )


def build(arm, seed):
    torch.manual_seed(seed)
    return Encoder(arm).cuda()


def run(args):
    data = np.load(args.corpus, mmap_mode="r")
    assert data.dtype == np.uint16
    cache = {}
    rows = []
    for seed in args.seeds:
        offsets, val = windows(data, args.steps, args.val_batches, seed)

        def batch(start, rate, rng, evaluation):
            ids, labels, pos, cu = examples(
                data[start : start + TOKENS],
                TOKENS,
                mlm=True,
                seed=rng,
                rate=rate,
                evaluation=evaluation,
            )
            return ids, labels, pos, cu[:2]

        valid = [batch(o, 0.15, 901 + i, True) for i, o in enumerate(val)]
        draws = [
            batch(o, step_policy(i, args.steps, args.lr)[1], seed + i, False)
            for i, o in enumerate(offsets, 1)
        ]
        init = build("base", seed)
        count = sum(t.numel() for t in init.parameters())
        h = hashlib.sha256()
        digest(h, (t.cpu() for t in init.parameters()))
        initial = h.hexdigest()
        vh = hashlib.sha256()
        for v in valid:
            digest(vh, v)
        targets = [int((v[1] != IGNORE).sum()) for v in valid]

        def score(trainer, valid=valid, targets=targets):
            metrics = [torch.stack(trainer.replay(v)).tolist() for v in valid]
            return {
                "bits": sum(
                    loss * n for (loss, _), n in zip(metrics, targets, strict=True)
                )
                / sum(targets)
                / math.log(2),
                "accuracy": sum(hit for _, hit in metrics) / sum(targets),
                "targets": sum(targets),
            }

        for arm in args.arms:
            if arm not in cache:
                model = build(arm, seed)
                model.load_state_dict(init.state_dict())
                tr = Trainer(
                    torch.compile(
                        model,
                        fullgraph=True,
                        dynamic=False,
                        options={"triton.cudagraphs": False},
                    )
                )
                tr.capture(valid[0])
                tr.prepare_update()
                cache[arm] = tr
            tr = cache[arm]
            with torch.no_grad():
                torch._foreach_copy_(tr.params, list(init.parameters()))
                torch._foreach_copy_(tr.master, list(init.parameters()))
            tr.reset_optimizer()
            h = hashlib.sha256()
            digest(h, (t.cpu() for t in tr.params))
            assert initial == h.hexdigest()
            h = hashlib.sha256()
            history = []
            curve = []
            start = time.monotonic()
            for i in range(args.steps + 1):
                if i:
                    draw = draws[i - 1]
                    digest(h, draw)
                    loss, norm = tr.step(draw, step_policy(i, args.steps, args.lr)[0])
                    if not math.isfinite(loss + norm):
                        raise FloatingPointError((arm, seed, i))
                    history.append({"step": i, "loss": loss, "norm": norm})
                if i in (0, args.steps // 4, args.steps // 2, args.steps):
                    native = score(tr)
                    curve.append({"step": i, "stream": h.hexdigest(), "native": native})
                    print(arm, seed, i, native, flush=True)
            elapsed = time.monotonic() - start
            # Reuse the baseline validation graph only after its training run.
            common = cache["base"]
            with torch.no_grad():
                torch._foreach_copy_(common.params, tr.params)
            common_score = score(common)
            row = {
                "arm": arm,
                "initial": initial,
                "stream": h.hexdigest(),
                "meta": {
                    "task": "FineWeb byte MLM",
                    "seed": seed,
                    "steps": args.steps,
                    "tokens": TOKENS,
                    "parameters": count,
                    "lr": args.lr,
                    "attention": "512 QK RMSNorm RoPE",
                    "validation": vh.hexdigest(),
                    "device": torch.cuda.get_device_name(),
                    "torch": str(torch.__version__),
                },
                "history": history,
                "curve": curve,
                "native": native,
                "common": common_score,
                "elapsed": elapsed,
            }
            if arm == "base":
                reference_stream = row["stream"]
            elif row["stream"] != reference_stream:
                raise RuntimeError("Paired training streams differ")
            rows.append(row)
            args.output.write_text(json.dumps(rows, allow_nan=False))
            print("completed", arm, seed, common_score, elapsed, flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[841, 842, 843])
    p.add_argument("--steps", type=int, default=3072)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--val-batches", type=int, default=48)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["base", "mixed", "nvfp4"],
        choices=["base", "mixed", "nvfp4", "nvfp4_mixed", "nvfp4_46"],
    )
    args = p.parse_args()
    if args.arms[0] != "base" or args.steps < 2:
        p.error("Run base first and at least two steps")
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        torch._dynamo.config.patch(recompile_limit=24),
    ):
        run(args)
