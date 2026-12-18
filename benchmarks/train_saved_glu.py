"""Paired public Q/K prologue and GLU storage study using BF16 projections and attention."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import rtx
from benchmarks.train_byte_attention import HEADS, Block, ByteLM, capture, evaluate, examples, linear, split_windows, step_policy
from benchmarks.train_decoder import _sha256

# Keep attention, including score arithmetic and V, identical across arms.
# Q/K output, Q/K derivative source, GLU forward product, GLU saved product.
ARMS = {
    "bf16": ("dense", "input", "bf16", "bf16"),
    "saved": ("dense", "input", "bf16", "mxfp8"),
    "glu": ("dense", "input", "mxfp8", "mxfp8"),
    "qk_residual": ("mxfp8", "residual", "bf16", "bf16"),
    "qk_input": ("mxfp8", "input", "bf16", "bf16"),
    "qk": ("mxfp8", "output", "bf16", "bf16"),
    "both": ("mxfp8", "output", "mxfp8", "mxfp8"),
}
NATIVE = {f"native_{state}": ("dense", "input", "native", state)
          for state in ("recompute", "bf16", "mxfp8")}
STANDALONE = {f"standalone_{state}": ("dense", "input", "standalone", state)
              for state in ("bf16", "mxfp8")}
POLICIES = ARMS | NATIVE | STANDALONE


class SavedBlock(Block):
    def forward(self, x, sin, cos, cu, bound):
        mixed = linear(self.qkv, self.pre(x)).view(len(x), -1, self.head_dim)
        q, k, v = (a.contiguous() for a in mixed.split((HEADS, self.kv_heads, self.kv_heads), dim=1))
        q, k = self.qk(q, k, sin, cos)
        if self.qk.output_format == "mxfp8":
            q, k = q.dequantize(), k.dequantize()
        heads = rtx.flash_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                    max_seqlen_q=bound, max_seqlen_k=bound, causal=self.causal)
        x = x + linear(self.proj, heads.flatten(1))
        if self.hidden == "standalone":
            h = rtx.mxfp8_glu(self.mid(x).bfloat16(), self.up.weight.bfloat16(),
                               activation=self.activation, backward_state=self.saved)
            return x + linear(self.down, h)
        if self.hidden == "native":
            return x + rtx.mxfp8_mlp(self.mid(x).bfloat16(), self.up.weight.bfloat16(),
                                      self.down.weight.bfloat16(), activation=self.activation,
                                      backward_state=self.saved)
        return x + rtx.glu_down(linear(self.up, self.mid(x)), self.down.weight.bfloat16(),
                                activation=self.activation, hidden_dtype=self.hidden, backward_state=self.saved)


def configure(model, arm, activation):
    for b in model.blocks:
        b.__class__ = SavedBlock
        b.activation = activation
        b.qk.output_format, b.qk.backward_state, b.hidden, b.saved = POLICIES[arm]


def train(args, data, offsets, val, arm):
    torch.manual_seed(args.seed)
    model = ByteLM(args.task, False, args.layers, args.bound, args.head_dim)
    configure(model, arm, args.activation)
    initial = hashlib.sha256()
    for p in model.parameters():
        initial.update(p.detach().numpy().tobytes())
    model.cuda()
    params = list(model.parameters())
    opt = torch.optim.AdamW([dict(params=[p for p in params if p.ndim == 2], weight_decay=.1),
                             dict(params=[p for p in params if p.ndim != 2], weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)

    def batch(i, offset, rate):
        return examples(data[offset:offset+args.tokens], args.bound, mlm=args.task == "bidi",
                        seed=args.seed+i, rate=rate)

    buffers = tuple(x.cuda() for x in batch(1, offsets[0], .30))
    graph, loss = capture(model, buffers)
    digest = hashlib.sha256()
    history, curve = [], []
    start = time.monotonic()
    for i, offset in enumerate(offsets, 1):
        lr, rate = step_policy(i, args.steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        for dst, source in zip(buffers, batch(i, offset, rate), strict=True):
            digest.update(source.numpy().tobytes())
            dst.copy_(source, non_blocking=True)
        graph.replay()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
        opt.step()
        bits, grad = torch.stack((loss / math.log(2), norm)).tolist()
        if not math.isfinite(bits + grad):
            raise FloatingPointError((arm, i))
        history.append((bits, grad))
        if i % 256 == 0 or i == args.steps:
            score = evaluate(model, val[:16])
            curve.append(dict(step=i, bits=score["bits"], digest=digest.hexdigest()))
            print(arm, i, score["bits"], round(time.monotonic()-start, 1), flush=True)
    del graph, loss
    tensors = params + [opt.state[p][k] for p in params for k in ("exp_avg", "exp_avg_sq")]
    if not torch.stack([torch.isfinite(v).all() for v in tensors]).all().item():
        raise FloatingPointError("Nonfinite weights or optimizer moments")
    if args.save_weights:
        torch.save(model.state_dict(), args.output / f"{args.task}_{args.activation}_{args.seed}_{arm}.pt")
    native = evaluate(model, val)
    configure(model, "bf16", args.activation)
    common = evaluate(model, val)
    print("final", args.seed, arm, native["bits"], common["bits"], flush=True)
    return dict(arm=arm, policy=POLICIES[arm], initial=initial.hexdigest(), stream=digest.hexdigest(),
                parameters=sum(p.numel() for p in params), history=history, curve=curve,
                native=native, common=common)


def main(args):
    if args.activation == "situ" and any(arm not in ARMS for arm in args.arms):
        raise ValueError("SiTU is supported in the BF16 projection study only")
    torch.use_deterministic_algorithms(True)
    data = np.load(args.corpus, mmap_mode="r")
    offsets, val = split_windows(data, args.tokens, args.steps, args.val_batches, args.seed)
    validation = [tuple(x.cuda() for x in examples(data[o:o+args.tokens], args.bound, mlm=args.task == "bidi",
                                                   seed=71825+i, evaluation=True))
                  for i, o in enumerate(val)]
    sources = [Path(__file__), Path(__file__).with_name("train_byte_attention.py"),
               Path(rtx.__file__).with_name("_glu_saved.py"), Path(rtx.__file__).with_name("qk_prologue.py")]
    meta = dict(seed=args.seed, tokens=args.tokens, steps=args.steps, lr=args.lr, layers=args.layers,
                bound=args.bound, val_start=val.start, torch=str(torch.__version__), head_dim=args.head_dim,
                device=torch.cuda.get_device_name(), corpus_sha256=_sha256(args.corpus), task=args.task,
                source={p.name: _sha256(p) for p in sources}, activation=args.activation)
    args.output.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        target = args.output / f"{args.task}_{args.activation}_{args.seed}_{arm}.json"
        if target.exists():
            raise FileExistsError(target)
        item = train(args, data, offsets, validation, arm)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(meta=meta, **item), allow_nan=False) + "\n")
        temp.replace(target)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-weights", action="store_true")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--bound", type=int, default=1024)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--layers", type=int, default=18)
    p.add_argument("--head-dim", type=int, choices=(64, 128), default=64)
    p.add_argument("--lr", type=float, default=.0004)
    p.add_argument("--val-batches", type=int, default=256)
    p.add_argument("--task", choices=("bidi","causal","causal_gqa"), default="bidi")
    p.add_argument("--activation", choices=("silu", "situ", "gelu", "relu"), default="silu")
    p.add_argument("--arms", nargs="+", choices=POLICIES, default=[arm for arm in ARMS if arm != "qk_residual"])
    with torch.cuda.stream(torch.cuda.Stream()):
        main(p.parse_args())
