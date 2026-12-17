"""Matched byte-level masked and causal LM training with RTX packed attention."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rtx
from benchmarks.train_decoder import (
    DOCUMENT_SEPARATOR as SEP, TINYSTORIES_TRAIN_SHARD, _atomic_json, _atomic_torch_save,
    _git_commit, _prepare_corpus, _sha256,
)
from rtx._qk_mxfp8_projected import packed_projected_attention

MASK = 257
IGNORE = -100
HEADS = 8
SLOTS = 64
TASKS = ("bidi", "causal", "causal_gqa")


def examples(data, bound, *, mlm, seed, rate=.15, evaluation=False):
    """Each block is a sequence of documents. Split long ones and restart RoPE."""
    ids = np.array(data, dtype=np.int64)
    ends = np.flatnonzero(ids == SEP) + 1
    if not len(ends) or ends[-1] != len(ids):
        ends = np.append(ends, len(ids))
    cuts = [0]
    for end in ends:
        cuts.extend(range(cuts[-1] + bound, end, bound))
        cuts.append(int(end))
    if len(cuts) > SLOTS + 1:
        raise ValueError("too many packed segments for one step")
    pos = np.arange(len(ids)) - np.repeat(cuts[:-1], np.diff(cuts))
    cu = np.full(SLOTS + 1, len(ids), dtype=np.int32)
    cu[:len(cuts)] = cuts
    if mlm:
        rng = np.random.default_rng(seed)
        chosen = (rng.random(len(ids)) < rate) & (ids != SEP)
        labels = np.where(chosen, ids, IGNORE)
        # Score only genuinely hidden bytes during validation.
        draw = np.zeros(len(ids)) if evaluation else rng.random(len(ids))
        ids[chosen & (draw < .8)] = MASK
        randomize = chosen & (draw >= .8) & (draw < .9)
        ids[randomize] = rng.integers(256, size=randomize.sum())
    else:
        labels = np.roll(ids, -1)
        labels[np.asarray(cuts[1:]) - 1] = IGNORE
    if not (labels != IGNORE).any():
        raise ValueError("empty prediction set")
    return tuple(torch.from_numpy(a) for a in (ids, labels, pos, cu))


def split_windows(data, tokens, steps, val_batches, seed):
    """Sample non-overlapping windows without replacement. Hold out final documents."""
    end = len(data) - tokens * val_batches
    if end <= 0:
        raise ValueError("validation set too large")
    # Drop the document straddling the boundary from the training pool.
    split = end
    while split and data[split - 1] != SEP:
        split -= 1
    if steps > split // tokens:
        raise ValueError("more steps than disjoint training windows")
    train = np.random.default_rng(seed).permutation(split // tokens)[:steps] * tokens
    return train, range(end, len(data), tokens)


def linear(layer, x):
    return F.linear(x.bfloat16(), layer.weight.bfloat16())


class Block(nn.Module):
    def __init__(self, kv_heads, causal, mx, head_dim):
        super().__init__()
        self.head_dim = head_dim
        width = HEADS * head_dim
        ff = width * 3 // 2
        self.kv_heads, self.causal, self.mx = kv_heads, causal, mx
        self.pre = nn.LayerNorm(width, bias=False)
        self.qkv = nn.Linear(width, width + 2 * kv_heads * head_dim, bias=False)
        self.qk = rtx.RMSNormRoPEScale(HEADS, head_dim, initial_scale=1., tuning_policy=False,
                                       output_format="mxfp8" if mx else "dense")
        self.proj = nn.Linear(width, width, bias=False)
        self.mid = nn.LayerNorm(width, bias=False)
        self.up = nn.Linear(width, 2 * ff, bias=False)
        self.down = nn.Linear(ff, width, bias=False)

    def forward(self, x, sin, cos, cu, bound):
        mixed = linear(self.qkv, self.pre(x)).view(len(x), -1, self.head_dim)
        q, k, v = (a.contiguous() for a in mixed.split((HEADS, self.kv_heads, self.kv_heads), dim=1))
        if self.mx:
            attn = packed_projected_attention(self.qk, q, k, v, self.proj.weight.bfloat16(),
                                              sin, cos, cu, bound, causal=self.causal, schedule=8)
        else:
            q, k = self.qk(q, k, sin, cos)
            heads = rtx.flash_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                        max_seqlen_q=bound, max_seqlen_k=bound, causal=self.causal)
            attn = linear(self.proj, heads.flatten(1))
        x = x + attn
        gate, value = linear(self.up, self.mid(x)).chunk(2, dim=-1)
        return x + linear(self.down, F.gelu(gate) * value)


class ByteLM(nn.Module):
    def __init__(self, task, mx, layers, bound, head_dim=64):
        super().__init__()
        self.bound = bound
        width = HEADS * head_dim
        self.embed = nn.Embedding(MASK + 1, width)
        self.blocks = nn.ModuleList(Block(2 if task == "causal_gqa" else HEADS, task != "bidi", mx, head_dim)
                                    for _ in range(layers))
        self.norm = nn.LayerNorm(width, bias=False)
        phase = torch.outer(torch.arange(bound).float(), 160000. ** (-torch.arange(head_dim // 2) / (head_dim // 2)))
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.register_buffer("cos", phase.cos(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=.02)
        for block in self.blocks:
            for proj in (block.proj, block.down):
                nn.init.normal_(proj.weight, std=.02 / math.sqrt(2 * layers))

    def forward(self, ids, pos, cu):
        x = self.embed(ids)
        sin, cos = self.sin[pos], self.cos[pos]
        for block in self.blocks:
            x = block(x, sin, cos, cu, self.bound)
        return F.linear(self.norm(x).bfloat16(), self.embed.weight[:MASK].bfloat16()).float()


def step_policy(step, steps, peak):
    warm = max(1, steps // 16)
    decay = max(1, steps // 5)
    progress = max(0., (step - (steps - decay)) / decay)
    lr = peak * min(1., step / warm) * (.55 + .45 * math.cos(math.pi * progress))
    return lr, .15 if progress > 0 else .30


@torch.no_grad()
def evaluate(model, batches):
    stats = []
    for ids, labels, pos, cu in batches:
        logits = model(ids, pos, cu)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        stats.append(torch.stack((loss, (labels != IGNORE).sum(), (logits.argmax(-1) == labels).sum())))
    rows = torch.stack(stats).cpu().tolist()
    nll, targets, hits = map(sum, zip(*rows))
    return dict(nll=nll / targets, bits=nll / targets / math.log(2), accuracy=hits / targets,
                targets=int(targets), batches=rows)


def capture(model, buffers):
    ids, labels, pos, cu = buffers

    def backward():
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(ids, pos, cu), labels)
        loss.backward()
        return loss.detach()

    for _ in range(3):
        eager = backward().item()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = backward()
    graph.replay()
    if not math.isclose(loss.item(), eager, abs_tol=1e-4):
        raise RuntimeError("CUDA graph and eager loss disagree")
    return graph, loss


def train(args, task, data, train_offsets, val_offsets, provenance):
    mx = args.precision == "mx"
    folder = args.output / task / args.precision
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    model = ByteLM(task, mx, args.layers, args.bound, args.head_dim)
    initial = hashlib.sha256()
    for p in model.parameters():
        initial.update(p.detach().numpy().tobytes())
    model.cuda()
    params = list(model.parameters())
    decay = [p for p in params if p.ndim == 2]
    other = [p for p in params if p.ndim != 2]
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=.1), dict(params=other, weight_decay=0.)],
                                  lr=args.lr, betas=(.9, .95), fused=True)
    meta = dict(provenance, task=task, initial_sha256=initial.hexdigest(),
                parameters=sum(p.numel() for p in params))
    _atomic_json(folder / "config.json", meta)

    def make(offset, seed, rate=.15, evaluation=False):
        return examples(data[offset:offset + args.tokens], args.bound, mlm=task == "bidi",
                        seed=seed, rate=rate, evaluation=evaluation)

    val = [tuple(t.cuda() for t in make(start, i + 98231, evaluation=True))
           for i, start in enumerate(val_offsets)]
    buffers = tuple(t.cuda() for t in make(train_offsets[0], args.seed + 1, .30))
    graph, loss = capture(model, buffers)
    evidence = folder / "metrics.jsonl"

    def log(**row):
        line = json.dumps(row, allow_nan=False)
        with evidence.open("a") as file:
            print(line, file=file)
        if "validation" in row:
            print(task, args.precision, row["step"], row["validation"]["bits"],
                  row["validation"]["accuracy"], flush=True)

    log(step=0, validation=evaluate(model, val))
    digest = hashlib.sha256()
    start = time.perf_counter()
    for step, offset in enumerate(train_offsets, 1):
        lr, rate = step_policy(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = make(offset, args.seed + step, rate)
        for slot, source in zip(buffers, batch, strict=True):
            digest.update(source.numpy().tobytes())
            slot.copy_(source, non_blocking=True)
        graph.replay()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
        optimizer.step()
        train_loss, grad_norm = torch.stack((loss, norm)).tolist()
        if not math.isfinite(train_loss + grad_norm):
            raise FloatingPointError(f"nonfinite at step {step}")
        row = dict(step=step, train_nll=train_loss, grad_norm=grad_norm, lr=lr)
        if step % args.interval == 0 or step == args.steps:
            row.update(validation=evaluate(model, val), elapsed_s=time.perf_counter() - start,
                       stream_sha256=digest.hexdigest())
        log(**row)
        if step == args.steps or (args.checkpoint_interval and step % args.checkpoint_interval == 0):
            _atomic_torch_save(folder / "last.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                                        step=step, config=meta))
    # Rescore with the other arithmetic on identical weights to separate the
    # effects of training and evaluation precision.
    alternate = ByteLM(task, not mx, args.layers, args.bound, args.head_dim).cuda()
    alternate.load_state_dict(model.state_dict())
    log(step=args.steps, alternate_validation=evaluate(alternate, val))
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "mx"), required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("training_data/tinystories-train-00000.parquet"))
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--bound", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--head-dim", type=int, choices=(64, 128), default=64)
    parser.add_argument("--interval", type=int, default=256)
    parser.add_argument("--checkpoint-interval", type=int, default=0, help="overwrite last.pt periodically")
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.0004)
    parser.add_argument("--seed", type=int, default=841)
    args = parser.parse_args()
    if args.checkpoint_interval < 0:
        parser.error("checkpoint interval must be non-negative")
    if min(args.steps, args.tokens, args.layers, args.bound, args.interval, args.val_batches) < 1:
        parser.error("training dimensions and intervals must be positive")
    if args.bound > 8192 or args.tokens > args.bound * SLOTS or not 0 < args.lr < 1:
        parser.error("invalid packed shape or learning rate")
    if args.corpus.suffix == ".npy":
        path = args.corpus
        data = np.load(path, mmap_mode="r")
        if data.ndim != 1 or data.dtype != np.uint16 or data.max() > SEP:
            parser.error("expected a vector of uint16 byte IDs and document separators")
    else:
        path, data = _prepare_corpus(args.corpus, url=TINYSTORIES_TRAIN_SHARD)
    train_offsets, val_offsets = split_windows(data, args.tokens, args.steps, args.val_batches, args.seed)
    meta = dict(vars(args), corpus=str(args.corpus), output=str(args.output), corpus_sha256=_sha256(path),
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), git=_git_commit(),
                script_sha256=_sha256(Path(__file__)), validation_start=val_offsets.start)
    with torch.cuda.stream(torch.cuda.Stream()):
        for task in args.tasks:
            train(args, task, data, train_offsets, val_offsets, meta)


if __name__ == "__main__":
    main()
