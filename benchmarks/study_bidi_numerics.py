"""Replay matched packed byte-MLM checkpoints. All policies here are diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import rtx
from benchmarks.train_byte_attention import (
    IGNORE,
    Block,
    ByteLM,
    examples,
    linear,
    split_windows,
)
from benchmarks.train_decoder import _atomic_json, _sha256
from rtx._qk_mxfp8_pv import pack_mx_pv_value


def quantize(x, *, square=True):
    """Independent E4M3/E8M0 round trip, last axes are tokens and channels."""
    a, b = x.shape[-2:]
    m = 32 if square else 1
    padded = F.pad(x.float(), (0, -b % 32, 0, -a % m))
    groups = padded.unflatten(-1, (-1, 32)).unflatten(-3, (-1, m))
    maximum = groups.abs().amax((-3, -1), keepdim=True)
    scale = (maximum / 448).log2().ceil().clamp_min(-126).exp2()
    decoded = (groups / scale).to(torch.float8_e4m3fn).float() * scale
    return decoded.reshape_as(padded)[..., :a, :b]


def decoded(x, cu, bound, rows=False):
    if rows:
        return quantize(x, square=False).bfloat16()
    data, codes = pack_mx_pv_value(x, cu, bound)
    scale = (codes.int() << 23).view(torch.float32)
    return (data.float().unflatten(-1, (-1, 32)) * scale[..., None]).flatten(-2).bfloat16()


def attention(policy, q, k, v, cu, bound):
    opts = {"cu_seqlens_q": cu, "cu_seqlens_k": cu, "max_seqlen_q": bound, "max_seqlen_k": bound}
    if policy in ("gain_k", "gain_qk"):
        from rtx._mxfp8_gain import gain_attention

        return gain_attention(q, k, v, cu, bound, both=policy == "gain_qk")
    if policy == "panels":
        return rtx.mxfp8_flash_attention(q, k, v, **opts)
    if policy != "bf16":
        if policy not in ("q", "k", "v", "qk", "qkv", "row_qk"):
            raise ValueError(policy)
        q, k, v = (
            decoded(t, cu, bound, policy == "row_qk") if name in policy else t
            for name, t in zip("qkv", (q, k, v))
        )
    return rtx.flash_attention(q, k, v, **opts)


class StudyBlock(Block):
    policy = "bf16"
    record = False

    def forward(self, x, sin, cos, cu, bound):
        z = self.pre(x).bfloat16()
        if isinstance(self.policy, str) and self.policy.startswith("projected"):
            weights = self.qkv.weight.bfloat16().chunk(3)
            config = rtx.MXFP8AttentionConfig(backward_state=self.policy.split("_")[-1])
            y = rtx.mxfp8_attention(
                z,
                *weights,
                self.proj.weight.bfloat16(),
                head_dim=self.head_dim,
                cu_seqlens=cu,
                max_seqlen=bound,
                qk_weight=self.qk.rmsnorm_weight,
                log_gain=self.qk.scales,
                sin=sin,
                cos=cos,
                eps=self.qk.eps,
                config=config,
            )
        else:
            q, k, v = (
                t.contiguous() for t in linear(self.qkv, z).view(len(x), 24, self.head_dim).chunk(3, 1)
            )
            q, k = self.qk(q, k, sin, cos)
            if callable(self.policy):
                heads = self.policy(q, k, v, cu, bound)
            else:
                heads = attention(self.policy, q, k, v, cu, bound)
            if self.record:
                self.tape = q, k, v, heads
                heads.retain_grad()
            y = linear(self.proj, heads.flatten(1))
        x = x + y
        a, b = linear(self.up, self.mid(x)).float().chunk(2, -1)
        return x + linear(self.down, F.silu(a) * b)


def assign(model, policy):
    for i, block in enumerate(model.blocks):
        block.policy = policy[i] if isinstance(policy, (list, tuple)) else policy


def restore(path, corpus):
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["meta"]
    if meta["task"] != "bidi" or meta["activation"] != "silu" or meta["corpus"] != _sha256(corpus):
        raise ValueError("Expected a matching SiLU packed byte-MLM and corpus")
    model = ByteLM("bidi", False, meta["depth"], meta["bound"], meta["dim"])
    model.load_state_dict(state["model"])
    for block in model.blocks:
        block.__class__ = StudyBlock
        block.qk.backward_state = "input"
    del state["model"]
    data = np.load(corpus, mmap_mode="r")
    _, offsets = split_windows(data, meta["tokens"], meta["steps"], 160, meta["seed"])
    digest = hashlib.sha256()
    batches = []
    for i, offset in enumerate(offsets):
        batch = examples(
            data[offset : offset + meta["tokens"]], meta["bound"], mlm=True, seed=73401 + i, evaluation=True
        )
        for value in batch:
            digest.update(value.numpy().tobytes())
        batches.append(batch)
    if digest.hexdigest() != meta["validation"]:
        raise ValueError("validation stream mismatch")
    return model.cuda(), state, batches


@torch.no_grad()
def score(model, batches):
    ids, labels, pos, cu = buffers = tuple(x.cuda() for x in batches[0])

    def run():
        logits = model(ids, pos, cu)
        return torch.stack(
            (
                F.cross_entropy(logits, labels, reduction="sum"),
                (labels != IGNORE).sum(),
                (logits.argmax(-1) == labels).sum(),
            )
        )

    run()
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        stats = run()
    rows = []
    for batch in batches:
        for dst, src in zip(buffers, batch, strict=True):
            dst.copy_(src, non_blocking=True)
        graph.replay()
        rows.append(stats.clone())
    rows = torch.stack(rows).cpu()
    loss, n, hits = rows.double().sum(0).tolist()
    if not math.isfinite(loss) or not n:
        raise ArithmeticError("invalid evaluation")
    return {"bits": loss / n / math.log(2), "targets": int(n), "accuracy": hits / n, "batches": rows.tolist()}


def policies(depth):
    configs = {p: p for p in ("bf16", "panels", "q", "k", "qk", "row_qk", "v", "qkv", "projected_output")}
    for i in range(0, depth, 3):
        configs[f"wide_{i}"] = ["bf16" if i <= j < i + 3 else "panels" for j in range(depth)]
    for n in (1, 2, 3, 4, 6):
        if n <= depth:
            configs[f"tail_{n}"] = ["panels"] * (depth - n) + ["bf16"] * n
    for i in range(depth):
        configs[f"only_{i}"] = ["bf16" if i == j else "panels" for j in range(depth)]
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--windows", type=int, default=32, choices=range(1, 129))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    if args.start < 0 or args.start + args.windows > 128:
        parser.error("outside the 128 scoring windows")
    with torch.cuda.stream(torch.cuda.Stream()):
        model, state, batches = restore(args.checkpoint, args.corpus)
        report = {
            "meta": state["meta"],
            "arm": state["arm"],
            "checkpoint": _sha256(args.checkpoint),
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(),
            "start": args.start,
            "windows": args.windows,
            "scores": {},
        }
        choices = policies(len(model.blocks))
        selected = args.arms or list(choices)
        choices.update(gain_k="gain_k", gain_qk="gain_qk")
        for name in selected:
            assign(model, choices[name])
            result = score(model, batches[args.start : args.start + args.windows])
            report["scores"][name] = result
            print(name, result["bits"], result["accuracy"], flush=True)
            _atomic_json(args.output, report)


if __name__ == "__main__":
    main()
