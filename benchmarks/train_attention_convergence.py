"""Compare MXFP8 schedules or output projection storage on a matched 151M byte encoder."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rtx
from rtx._qk_mxfp8_schedule import PANELS, PLANS
from rtx.self_attention import _run
from benchmarks.train_byte_attention import MASK, SEP, capture, evaluate, examples, split_windows, step_policy
from benchmarks.train_decoder import _atomic_json, _atomic_torch_save, _sha256

WIDTH, HIDDEN, DEPTH, HEAD_DIM = 1024, 2048, 18, 64
BOUND, TOKENS, VAL, HOLDOUT = 4096, 16384, 32, 512
LOCAL = next(i for i, plan in enumerate(PLANS) if plan.local_dkv)
MLP = rtx.MXFP8MLPConfig(gate_backend="prequant", down_backend="prequant",
                          recompute_backend="prequant", backward_overlap=True)
PROJECTIONS = {mode: rtx.MXFP8AttentionConfig(qkv_projection=mode)
               for mode in ("combined", "separate")}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(WIDTH, bias=False)
        self.attn = rtx.MXFP8SelfAttention(WIDTH, head_dim=HEAD_DIM).float()
        self.mid = nn.LayerNorm(WIDTH, bias=False)
        self.up = nn.Linear(WIDTH, HIDDEN * 2, bias=False)
        self.down = nn.Linear(HIDDEN, WIDTH, bias=False)

    def forward(self, x, sin, cos, cu, arm):
        a = self.attn
        mode = "combined" if arm in ("both", "combined") else "separate"
        plan = LOCAL if arm in ("both", "local") else 0
        weights = tuple(m.weight.bfloat16() for m in (a.q_proj, a.k_proj, a.v_proj, a.out_proj))
        inputs = self.pre(x).bfloat16()
        if arm in ("bf16", "stack", "stack_fused"):
            if arm == "bf16":
                q, k, v = (F.linear(inputs, weight).view(-1, 8, HEAD_DIM) for weight in weights[:3])
                q, k = rtx.qknorm_rope_scale(q, k, a.qk_weight, a.log_gain, sin, cos, a.eps,
                                              tuning_policy=False)
                heads = rtx.flash_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                            max_seqlen_q=BOUND, max_seqlen_k=BOUND)
                update = F.linear(heads.flatten(1), weights[3])
            else:
                config = rtx.MXFP8AttentionConfig(
                    qkv_projection="combined", output_storage="mxfp8",
                    output_backward="mxfp8" if arm == "stack_fused" else "bf16")
                update = rtx.mxfp8_attention(inputs, *weights, head_dim=HEAD_DIM, cu_seqlens=cu,
                                             max_seqlen=BOUND, sin=sin, cos=cos, qk_weight=a.qk_weight,
                                             log_gain=a.log_gain, eps=a.eps, config=config)
            x = x + update
            hidden = self.mid(x).bfloat16()
            up, down = self.up.weight.bfloat16(), self.down.weight.bfloat16()
            if arm == "bf16":
                gate, value = F.linear(hidden, up).chunk(2, -1)
                return x + F.linear(F.gelu(gate) * value, down)
            return x + rtx.mxfp8_mlp(hidden, up, down, activation="gelu", config=MLP,
                                     backward_state="mxfp8")
        tensors = (inputs, *weights, a.qk_weight, a.log_gain, sin, cos)
        config = PROJECTIONS[mode]
        if arm == "output":
            config = rtx.MXFP8AttentionConfig(qkv_projection=mode, output_storage="mxfp8")
        x = x + _run(tensors, cu, BOUND, HEAD_DIM, False, a.eps, config, PANELS, plan)
        return x + rtx.mxfp8_mlp(self.mid(x).bfloat16(), self.up.weight.bfloat16(),
                                 self.down.weight.bfloat16(), activation="gelu", config=MLP)


class Encoder(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.embed = nn.Embedding(MASK + 1, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH, bias=False)
        phase = torch.outer(torch.arange(BOUND).float(), 160000. ** (-torch.arange(HEAD_DIM // 2) / (HEAD_DIM // 2)))
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.register_buffer("cos", phase.cos(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=.02)
        for block in self.blocks:
            for proj in (block.attn.out_proj, block.down):
                nn.init.normal_(proj.weight, std=.02 / math.sqrt(2 * DEPTH))
        assert all(p.dtype == torch.float32 for p in self.parameters())

    def forward(self, ids, pos, cu):
        x = self.embed(ids)
        sin, cos = self.sin[pos], self.cos[pos]
        for block in self.blocks:
            x = block(x, sin, cos, cu, self.arm)
        return F.linear(self.norm(x).bfloat16(), self.embed.weight[:MASK].bfloat16()).float()


def batches(data, offsets, seed):
    for i, start in enumerate(offsets):
        yield examples(data[start:start + TOKENS], BOUND, mlm=True, seed=seed+i, evaluation=True)


def digest_batch(digest, batch):
    for v in batch:
        digest.update(v.numpy().tobytes())


def train(args):
    folder = args.output / args.arm
    folder.mkdir(parents=True, exist_ok=False)
    data = np.load(args.corpus, mmap_mode="r")
    if data.ndim != 1 or data.dtype != np.uint16 or data.max() > SEP:
        raise ValueError("invalid byte corpus")
    # Hold out a contiguous tail. Leave a document boundary between the two eval sets.
    offsets, tail = split_windows(data, TOKENS, args.steps, VAL + HOLDOUT + 2, args.seed)
    gap = data[tail[HOLDOUT]:tail[-VAL]]
    if not (gap == SEP).any():
        raise ValueError("held-out sets overlap a document")
    torch.manual_seed(args.seed)
    model = Encoder(args.arm)
    initial = hashlib.sha256()
    for param in model.parameters():
        initial.update(param.detach().numpy().tobytes())
    model.cuda()
    params = list(model.parameters())
    groups = [dict(params=[p for p in params if (p.ndim == 2) == decay], weight_decay=.1 if decay else 0.)
              for decay in (True, False)]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(.9, .95), fused=True)
    val = []
    val_hash = hashlib.sha256()
    for batch in batches(data, tail[-VAL:], 98231):
        digest_batch(val_hash, batch)
        val.append(tuple(t.cuda() for t in batch))
    meta = dict(seed=args.seed, steps=args.steps, lr=args.lr, arm=args.arm, tokens=TOKENS, bound=BOUND,
                layers=DEPTH, width=WIDTH, hidden=HIDDEN, head_dim=HEAD_DIM, task="bidi", mlp="gelu",
                parameters=sum(p.numel() for p in params), initial=initial.hexdigest(),
                corpus_sha256=_sha256(args.corpus), validation=val_hash.hexdigest(),
                holdout_start=tail.start, val_start=tail[-VAL], holdout_batches=HOLDOUT,
                interval=args.interval, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                ordinal=os.environ.get("CUDA_VISIBLE_DEVICES"), source=_sha256(Path(__file__)))
    _atomic_json(folder / "config.json", meta)
    print("initialized", args.arm, meta["parameters"], meta["initial"], flush=True)

    def batch_at(i, offset, rate):
        return examples(data[offset:offset+TOKENS], BOUND, mlm=True, seed=args.seed+i, rate=rate)

    buffers = tuple(t.cuda() for t in batch_at(1, offsets[0], .30))
    graph, loss = capture(model, buffers)
    evidence = folder / "metrics.jsonl"
    stream = hashlib.sha256()
    targets = full_segments = 0
    start = time.monotonic()
    with evidence.open("x", buffering=1) as log:
        def record(row):
            row["elapsed_s"] = time.monotonic() - start
            print(json.dumps(row, allow_nan=False), file=log)
            if "validation" in row or row["step"] % 256 == 0:
                print(args.arm, row["step"], round(row["elapsed_s"], 2), row.get("train_nll"),
                      row.get("grad_norm"), row.get("validation", {}).get("bits"), flush=True)

        record(dict(step=0, validation=evaluate(model, val)))
        for i, offset in enumerate(offsets, 1):
            lr, rate = step_policy(i, args.steps, args.lr)
            for group in opt.param_groups:
                group["lr"] = lr
            batch = batch_at(i, offset, rate)
            digest_batch(stream, batch)
            targets += int((batch[1].numpy() != -100).sum())
            full_segments += int((np.diff(batch[3].numpy()) == BOUND).sum())
            for dst, src in zip(buffers, batch, strict=True):
                dst.copy_(src, non_blocking=True)
            graph.replay()
            norm = nn.utils.clip_grad_norm_(params, 1., foreach=True)
            opt.step()
            nll, grad = torch.stack((loss, norm)).tolist()
            if not math.isfinite(nll + grad):
                raise FloatingPointError((args.arm, i, nll, grad))
            row = dict(step=i, train_nll=nll, grad_norm=grad, lr=lr)
            if i % args.interval == 0 or i == args.steps:
                if i == args.steps:
                    tensors = [*params, *(v for values in opt.state.values() for v in values.values()
                                         if torch.is_tensor(v) and v.is_cuda)]
                    if not torch.stack([t.isfinite().all() for t in tensors]).all().item():
                        raise FloatingPointError("nonfinite parameter or AdamW state")
                    row["finite_state"] = True
                row.update(validation=evaluate(model, val), stream=stream.hexdigest(), targets=targets,
                           full_segments=full_segments, peak_bytes=torch.cuda.max_memory_allocated())
            record(row)
            if not args.pilot and (i % 8192 == 0 or i == args.steps):
                _atomic_torch_save(folder / "last.pt", dict(model=model.state_dict(), optimizer=opt.state_dict(),
                                                            step=i, stream=stream.hexdigest(), config=meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("reference", "both", "local", "combined", "output", "bf16", "stack", "stack_fused"), required=True)
    parser.add_argument("--seed", type=int, default=841)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--interval", type=int, default=1024)
    parser.add_argument("--pilot", action="store_true", help="Skip writing the rolling training checkpoint")
    args = parser.parse_args()
    if min(args.steps, args.interval) < 1 or not 0 < args.lr < 1:
        parser.error("invalid training budget")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
