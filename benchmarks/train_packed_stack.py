"""Paired packed training on the Imagenette patch bank or FineWeb bytes."""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn

import rtx
from benchmarks.train_byte_attention import examples, split_windows
from benchmarks.train_packed_imagenette import Images, optimizer

# Static shapes keep the number of graph specializations independent of
# image layout or packed document lengths. Each process runs one geometry.
CONFIG = rtx.MXFP8AttentionConfig(qkv_projection="combined")


class Geometry(NamedTuple):
    heads: int
    kv_heads: int
    dim: int
    depth: int
    tokens: int
    bound: int
    causal: bool


def encode(x, s, c, w, eps):
    z = F.rms_norm(x.float(), (x.shape[-1],), w, eps)
    a, b = z.chunk(2, -1)
    return torch.cat((a * c - b * s, b * c + a * s), -1)


class Block(nn.Module):
    def __init__(self, geometry):
        super().__init__()
        self.geometry = geometry
        H, K, D, _, _, _, lm = geometry
        W = H * D
        self.a = rtx.MXFP8SelfAttention(W, num_heads=H, num_kv_heads=K, head_dim=D, causal=lm).float()
        self.pre = nn.RMSNorm(W, eps=1e-5)
        self.mid = nn.RMSNorm(W, eps=1e-5)
        self.up = nn.Linear(W, 4 * W, bias=False)
        self.down = nn.Linear(2 * W, W, bias=False)

    def forward(self, x, cu, s, c, mx):
        H, K, D, _, _, BOUND, lm = self.geometry
        z = self.pre(x.float()).bfloat16()
        a = self.a
        weights = tuple(m.weight.bfloat16() for m in (a.q_proj, a.k_proj, a.v_proj, a.out_proj))
        if mx:
            y = rtx.mxfp8_attention(
                z,
                *weights,
                head_dim=D,
                cu_seqlens=cu,
                max_seqlen=BOUND,
                qk_weight=a.qk_weight,
                log_gain=a.log_gain,
                sin=s,
                cos=c,
                config=CONFIG,
                causal=lm,
                eps=a.eps,
            )
        else:
            q, k, v = F.linear(z, torch.cat(weights[:3])).unflatten(-1, (-1, D)).split((H, K, K), dim=1)
            q = (
                encode(q, s[:, None], c[:, None], a.qk_weight[0, 0], a.eps)
                * a.log_gain.flatten().exp()[None, :, None]
            )
            k = encode(k, s[:, None], c[:, None], a.qk_weight[1, 0], a.eps)
            y = varlen_attn(
                q.bfloat16(),
                k.bfloat16(),
                v,
                cu,
                cu,
                BOUND,
                BOUND,
                window_size=(-1, 0) if lm else (-1, -1),
                enable_gqa=lm,
            )
            y = F.linear(y.flatten(1), weights[3])
        x = x + y
        z = self.mid(x.float()).bfloat16()
        u, d = self.up.weight.bfloat16(), self.down.weight.bfloat16()
        if mx:
            y = rtx.mxfp8_mlp(z, u, d, backward_state="mxfp8")
        else:
            g, v = F.linear(z, u).float().chunk(2, -1)
            y = F.linear((F.silu(g) * v).bfloat16(), d)
        return x + y


class Model(nn.Module):
    def __init__(self, geometry):
        super().__init__()
        H, _, D, L, _, _, lm = geometry
        W = H * D
        self.lm = lm
        self.entry = nn.Embedding(257, W) if lm else nn.Linear(192, W, bias=False)
        self.blocks = nn.ModuleList(Block(geometry) for i in range(L))
        self.norm = nn.RMSNorm(W, eps=1e-5)
        if not lm:
            self.head = nn.Linear(W, 10, bias=False)
        with torch.no_grad():
            for param in self.parameters():
                if param.ndim == 2:
                    nn.init.trunc_normal_(param, std=0.02, a=-0.04, b=0.04)
            for b in self.blocks:
                for w in (b.a.out_proj.weight, b.down.weight):
                    w.mul_((2 * L) ** -0.5)

    def forward(self, batch, mx):
        lm = self.lm
        src, cu, s, c, pool, target = batch
        x = self.entry(src).bfloat16() if lm else F.linear(src, self.entry.weight.bfloat16())
        for b in self.blocks:
            x = b(x, cu, s, c, mx)
        if lm:
            logits = F.linear(self.norm(x.float()).bfloat16(), self.entry.weight.bfloat16()).float()
        else:
            logits = self.head(self.norm(pool @ x.float()))
        return F.cross_entropy(logits, target, label_smoothing=0.0 if lm else 0.1), logits.detach()


def sha(xs):
    h = hashlib.sha256()
    for x in xs:
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def data(args, geometry):
    _, _, D, _, T, BOUND, lm = geometry
    if lm:
        buf = np.load(args.data, mmap_mode="r")
        assert buf.dtype == np.uint16 and buf.ndim == 1
        offsets, val = split_windows(buf, T, 50000, 160, args.seed)
        phase = torch.outer(
            torch.arange(BOUND).float(), 160000.0 ** (-torch.arange(D // 2) / (D // 2))
        ).cuda()
        sin, cos = phase.sin(), phase.cos()

        def make(i):
            ids, labels, pos, cu = examples(buf[i : i + T], BOUND, mlm=False, seed=0)
            pos = pos.cuda()
            return ids.cuda(), cu.cuda(), sin[pos], cos[pos], None, labels.cuda()

        def train():
            for i in offsets:
                yield make(i), i.tobytes()

        def evaluate():
            for i in val[:24]:
                yield make(i), None

        return train(), evaluate, hashlib.sha256(buf).hexdigest()
    images = Images(args.data)

    def batch(desc):
        return images.batch(*desc[:3])

    def train():
        for epoch in range(120):
            for desc in images.epoch(args.seed + epoch):
                ids, slot, aug, _ = desc
                yield batch(desc), ids.tobytes() + bytes([slot]) + aug.tobytes()

    def evaluate():
        for desc in images.epoch(998, False):
            yield batch(desc), desc[-1]

    return train(), evaluate, images.index["pixels"]


@torch.no_grad()
def evaluate(models, validation):
    """Evaluate both checkpoints under BF16 and the RTX weights under native arithmetic."""
    result = {}
    for name, m in models.items():
        for mx in [False, True] if name == "rtx" else [False]:
            agg = torch.zeros(3, device="cuda", dtype=torch.float64)
            for b, n in validation():
                y = m(b, mx)[1][:n]
                target = b[-1][:n]
                agg[0] += F.cross_entropy(y, target, reduction="sum")
                agg[1] += (y.argmax(-1) == target).sum()
                agg[2] += (target != -100).sum()
            loss, correct, count = agg.tolist()
            result[name + ("_native" if mx else "_common")] = {
                "loss": loss / count,
                "acc": correct / count,
                "targets": count,
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["vit", "lm"])
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seconds", type=int, default=1200)
    p.add_argument("--seed", type=int, default=923)
    args = p.parse_args()
    if args.seconds < 1:
        p.error("seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    lm = args.task == "lm"
    geometry = (
        Geometry(16, 4, 128, 4, 8192, 2048, True) if lm else Geometry(12, 12, 64, 6, 16384, 4096, False)
    )
    train, val, corpus = data(args, geometry)
    model = Model(geometry)
    init = sha(model.parameters())
    models = {"bf16": copy.deepcopy(model).cuda(), "rtx": model.cuda()}
    params = {name: list(m.parameters()) for name, m in models.items()}
    lr = torch.zeros((), device="cuda")
    opts = {name: optimizer(m, lr) for name, m in models.items()}
    compiled = {
        name: torch.compile(m, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        for name, m in models.items()
    }
    info = {
        "task": args.task,
        "seed": args.seed,
        "torch": torch.__version__,
        "parameters": sum(p.numel() for p in params["rtx"]),
        "initial": init,
        "corpus": corpus,
        "tokens": geometry.tokens,
        "depth": geometry.depth,
        "geometry": geometry._asdict(),
    }
    print(info, flush=True)

    def step(name, b):
        loss, _ = compiled[name](b, name == "rtx")
        loss.backward()
        grad = nn.utils.clip_grad_norm_(params[name], 1.0, foreach=True)
        opts[name].step()
        opts[name].zero_grad(set_to_none=True)
        return loss.detach(), grad

    batch, _ = next(train)
    # Warm autograd, optimizer and compiled kernels with zero learning rate.
    for name in models:
        for _ in range(3):
            step(name, batch)
        for state in opts[name].state.values():
            for z in state.values():
                z.zero_()
        assert sha(params[name]) == init, "warmup altered weights"
        print("warmed", name, flush=True)

    def graphs():
        return torch._dynamo.utils.counters["stats"]["unique_graphs"]

    initial_graphs = graphs()
    digest = hashlib.sha256()
    start = time.monotonic()
    max_lr = 0.00022 if lm else 0.00035
    print("start", start, initial_graphs, flush=True)
    metrics = args.output / "metrics.jsonl"
    peaks = {k: 0 for k in models}
    ts = {k: [] for k in models}
    stream = torch.cuda.current_stream()
    tick, tock = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    last = 0.0
    # Alternate which arm runs first. Both see the identical batch and learning rate.
    for i, (batch, desc) in enumerate(train, 1):
        elapsed = time.monotonic() - start
        digest.update(desc)
        rate = (
            max_lr
            * min(1.0, i / 300)
            * (0.1 + 0.9 * math.cos(0.5 * math.pi * min(1.0, elapsed / args.seconds)) ** 2)
        )
        lr.fill_(rate)
        row = {"step": i, "lr": rate, "elapsed": elapsed}
        sample = i in (1, 10) or i % 200 == 0
        for key in ("bf16", "rtx") if i % 2 else ("rtx", "bf16"):
            if sample:
                before = [p.detach().clone() for p in params[key]]
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            tick.record(stream)
            loss, grad = step(key, batch)
            tock.record(stream)
            tock.synchronize()
            ms = tick.elapsed_time(tock)
            peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated() - base)
            if i > 10:
                ts[key].append(ms)
            row[key] = {"loss": loss.item(), "grad": grad.item(), "ms": ms}
            if sample:
                with torch.no_grad():
                    torch._foreach_sub_(before, params[key])
                row[key]["update"] = torch.stack(torch._foreach_norm(before)).norm().item()
                del before
        with metrics.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        if sample or elapsed - last > 45:
            print(i, round(elapsed, 1), *[row[k] for k in models], graphs(), flush=True)
            last = elapsed
        if time.monotonic() - start >= args.seconds:
            break
    info.update(
        elapsed=time.monotonic() - start,
        steps=i,
        stream=digest.hexdigest(),
        graphs_before=initial_graphs,
        graphs_after=graphs(),
        peak_step_bytes=peaks,
        ms={key: np.percentile(a, [50, 95, 99]).tolist() for key, a in ts.items() if a},
    )
    print("evaluation", info, flush=True)
    (args.output / "training.json").write_text(json.dumps(info, allow_nan=False))
    info["validation"] = evaluate(models, val)
    print(info["validation"])
    (args.output / "result.json").write_text(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()
