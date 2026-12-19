"""From-scratch, matched packed-byte training with four attention policies.

Run with python -m benchmarks.train_cute_byte OUTPUT --seed 923.
Each CUDA graph covers a complete forward and backward. All arms see the
same changing data buffers. Clipping and the AdamW update are timed too.
"""

import argparse
import copy
import hashlib
import itertools
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rtx
from benchmarks.bench_rtx_fa4 import backend_api
from benchmarks.train_byte_attention import (
    MASK,
    SEP,
    TASKS,
    capture,
    evaluate,
    examples,
    linear,
    split_windows,
    step_policy,
)
from benchmarks.train_decoder import (
    _atomic_json,
    _atomic_torch_save,
    _git_commit,
    _sha256,
)
from rtx import _mxfp8_cute as mx

POLICIES = ("fa2", "triton", "cute", "gain")
WIDTH, DEPTH, HEADS = 768, 4, 8
TOKENS, BOUND = 16384, 2048
LR = 4e-4


def geometry(task):
    # Adjust FFN width to keep the parameter count close across attention shapes.
    return (128, 2, 1280) if task == "causal_gqa" else (64, 8, 1536)


class Block(nn.Module):
    def __init__(self, task):
        super().__init__()
        d, kv, ff = geometry(task)
        self.d, self.kv, self.causal = d, kv, task != "bidi"
        self.pre = nn.LayerNorm(WIDTH, bias=False)
        self.qkv = nn.Linear(WIDTH, (HEADS + 2 * kv) * d, bias=False)
        self.qk = rtx.RMSNormRoPEScale(HEADS, d, eps=1e-6, initial_scale=1.0)
        self.proj = nn.Linear(HEADS * d, WIDTH, bias=False)
        self.mid = nn.LayerNorm(WIDTH, bias=False)
        self.up = nn.Linear(WIDTH, ff * 2, bias=False)
        self.down = nn.Linear(ff, WIDTH, bias=False)
        self.fa2, _ = backend_api("fa2", None)

    def forward(self, x, sin, cos, cu, policy):
        z = linear(self.qkv, self.pre(x)).view(len(x), -1, self.d)
        q, k, v = z.split((HEADS, self.kv, self.kv), dim=1)
        if policy == "fa2":
            q, k = self.qk(q, k, sin, cos)
            y = self.fa2(
                q,
                k,
                v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=BOUND,
                max_seqlen_k=BOUND,
                causal=self.causal,
                scale=None,
            )
        else:
            tables = (self.qk.rmsnorm_weight, self.qk.scales, sin, cos)
            y = mx.attention(
                q,
                k,
                v,
                cu,
                BOUND,
                tables=tables,
                eps=self.qk.eps,
                causal=self.causal,
                mode=int(policy == "gain"),
                plan=mx.CONTROL if policy == "triton" else None,
            )
        x = x + linear(self.proj, y.flatten(1))
        gate, up = linear(self.up, self.mid(x)).chunk(2, -1)
        return x + linear(self.down, F.gelu(gate) * up)


class Model(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.policy = "fa2"
        d, _, _ = geometry(task)
        self.embed = nn.Embedding(MASK + 1, WIDTH)
        self.blocks = nn.ModuleList(Block(task) for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH, bias=False)
        phase = torch.outer(torch.arange(BOUND).float(), 160000.0 ** (-torch.arange(d // 2) / (d // 2)))
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.register_buffer("cos", phase.cos(), persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for block in self.blocks:
            for proj in (block.proj, block.down):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * DEPTH))

    def forward(self, ids, pos, cu):
        x = self.embed(ids)
        s, c = self.sin[pos], self.cos[pos]
        for block in self.blocks:
            x = block(x, s, c, cu, self.policy)
        return F.linear(self.norm(x).bfloat16(), self.embed.weight[:MASK].bfloat16()).float()


def digest(h, tensors):
    for t in tensors:
        h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def train(args, task, data, sha):
    folder = args.output / f"{task}-{args.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    base = Model(task)
    initial = digest(hashlib.sha256(), base.parameters())
    nparams = sum(p.numel() for p in base.parameters())
    # Keep validation fixed across seeds and reserve full documents beyond training.
    offsets, val_offsets = split_windows(data, TOKENS, args.steps, 160, args.seed)

    def make(off, seed, rate=0.15, val=False):
        return examples(
            data[off : off + TOKENS], BOUND, mlm=task == "bidi", seed=seed, rate=rate, evaluation=val
        )

    hold = hashlib.sha256()
    val = []
    for j, offset in enumerate(val_offsets[: args.val_batches]):
        batch = make(offset, 98231 + j, val=True)
        digest(hold, batch)
        val.append(tuple(t.cuda() for t in batch))
    buffers = [t.cuda() for t in make(offsets[0], args.seed + 1, 0.30)]
    meta = {
        "task": task,
        "seed": args.seed,
        "corpus_sha256": sha,
        "steps": args.steps,
        "tokens": TOKENS,
        "bound": BOUND,
        "width": WIDTH,
        "layers": DEPTH,
        "heads": HEADS,
        "geometry": geometry(task),
        "validation_sha256": hold.hexdigest(),
        "val_batches": args.val_batches,
        "lr": LR,
        "source": {"git": _git_commit(), "script": _sha256(Path(__file__)), "torch": str(torch.__version__)},
    }
    records = []
    arms = {}
    print("setup", task, args.seed, nparams, torch.cuda.get_device_name(), flush=True)
    for policy in POLICIES:
        model = copy.deepcopy(base)
        assert digest(hashlib.sha256(), model.parameters()) == initial
        model.policy = policy
        model.cuda()
        params = list(model.parameters())
        groups = [
            {"params": [p for p in params if (p.ndim == 2) == decay], "weight_decay": 0.1 if decay else 0.0}
            for decay in (True, False)
        ]
        opt = torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.95), fused=True)
        graph, loss = capture(model, buffers)
        if any(p.grad is None for p in params):
            raise RuntimeError(f"{policy} has missing gradients")
        rec = {
            "arm": policy,
            "meta": meta,
            "initial": initial,
            "parameters": nparams,
            "history": [],
            "curve": [],
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device": torch.cuda.get_device_name(),
        }
        records.append(rec)
        arms[policy] = model, opt, graph, loss, params, rec
        print("captured", task, policy, loss.item(), flush=True)
    h = hashlib.sha256()
    targets = 0

    def score(step):
        for name, (model, opt, _, _, params, rec) in arms.items():
            tensors = params + [v[k] for v in opt.state.values() for k in ("exp_avg", "exp_avg_sq")]
            if not torch.stack([p.isfinite().all() for p in tensors]).all().item():
                raise ArithmeticError(f"nonfinite state at {step} for {name}")
            if step and (
                len(opt.state) != len(params) or any(int(v["step"]) != step for v in opt.state.values())
            ):
                raise ArithmeticError("optimizer step mismatch")
            scores = {}
            for policy in dict.fromkeys((name, "fa2")):
                model.policy = policy
                result = evaluate(model, val)
                result.pop("batches")
                if not math.isfinite(result["bits"]):
                    raise ArithmeticError(f"nonfinite validation at {step} for {name}")
                scores[policy] = result
            model.policy = name
            rec.update(native=scores[name], common=scores["fa2"], stream=h.hexdigest(), targets=targets)
            rec["curve"].append(
                {"step": step, "digest": h.hexdigest(), "native": rec["native"], "common": rec["common"]}
            )
            if step:
                times = [r[2] for r in rec["history"][min(32, step // 4) :]]
                rec.update(
                    median_ms=statistics.median(times), tokens_per_s=TOKENS * 1000 / statistics.median(times)
                )
        _atomic_json(folder / "metrics.json", records)
        print(
            "validation",
            task,
            args.seed,
            step,
            [
                (
                    r["arm"],
                    round(r["native"]["bits"], 5),
                    round(r["common"]["bits"], 5),
                    round(r.get("median_ms", 0), 3),
                )
                for r in records
            ],
            flush=True,
        )

    score(0)
    orders = list(itertools.permutations(POLICIES))
    events = {n: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for n in arms}
    start = time.perf_counter()
    for step, off in enumerate(offsets, 1):
        lr, rate = step_policy(step, args.steps, LR)
        batch = make(off, args.seed + step, rate)
        digest(h, batch)
        targets += int((batch[1] != -100).sum())
        for dst, src in zip(buffers, batch, strict=True):
            dst.copy_(src, non_blocking=True)
        order = orders[(step - 1) % len(orders)]
        stats = []
        for name in order:
            _, opt, graph, loss, params, _ = arms[name]
            for group in opt.param_groups:
                group["lr"] = lr
            a, b = events[name]
            a.record()
            graph.replay()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
            opt.step()
            b.record()
            stats.extend((loss, grad))
        observations = torch.stack(stats).tolist()
        if not all(map(math.isfinite, observations)):
            raise ArithmeticError((task, args.seed, step, observations))
        for idx, name in enumerate(order):
            a, b = events[name]
            rec = arms[name][-1]
            rec["history"].append(
                [observations[idx * 2] / math.log(2), observations[idx * 2 + 1], a.elapsed_time(b)]
            )
        if step == 1 or step % 128 == 0:
            print("progress", task, step, round(time.perf_counter() - start, 2), flush=True)
        if step % args.interval == 0 or step == args.steps:
            score(step)
    for name, (model, opt, *_) in arms.items():
        _atomic_torch_save(
            folder / f"{name}.pt",
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "meta": meta,
                "arm": name,
                "step": args.steps,
                "stream": h.hexdigest(),
            },
        )
    _atomic_json(
        folder / "complete.json",
        {
            "elapsed": time.perf_counter() - start,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "stream": h.hexdigest(),
        },
    )
    print("complete", task, args.seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy"))
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--interval", type=int, default=512)
    parser.add_argument("--val-batches", type=int, default=32)
    args = parser.parse_args()
    if min(args.steps, args.interval, args.val_batches) < 1 or args.val_batches > 160:
        parser.error("invalid steps, interval or validation count")
    data = np.load(args.corpus, mmap_mode="r")
    if data.ndim != 1 or data.dtype != np.uint16 or data.max() > SEP:
        raise ValueError("invalid corpus")
    sha = _sha256(args.corpus)
    for task in args.tasks:
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args, task, data, sha)
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
