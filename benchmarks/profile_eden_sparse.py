"""Time complete sparse updates and check steady state CuTe cache misses."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from rtx.kernels.mxfp8_saved import _compile
from rtx.kernels.situ_eden import prepare

from .eden_sparse import SparseSiTU
from .train_dense_situ import make_training_step
from .train_eden_projection import HiddenMuon, Projection

PHASES = ("forward", "backward", "master_grads", "clip", "optimizer", "weight_copy")


def profile(args):
    ref = json.loads(args.reference.read_text())
    arm = ref["projections"]
    if ref["mlp"] != {"fixed": "eden_sparse_situ", "mx": "mx_sparse_situ"}[arm]:
        raise ValueError("Expected full sparse arm")
    args.steps, args.seq, args.batch, args.expert_width = (
        ref["steps"],
        ref["seq"],
        ref["batch"],
        ref["width"],
    )
    args.experts = False
    args.mode = "bf16"
    args.plans = args.expert_plan = None
    token_count = args.batch * (args.seq + 1)
    source = np.load(args.tokens, mmap_mode="r")
    ids = torch.as_tensor(
        source[: args.steps * token_count].astype(np.int64), device="cuda"
    ).view(args.steps, args.batch, -1)
    muon = ref["optimizer"] == "Muon+AdamW"

    def configure(model):
        for layer in model.layers:
            layer.mlp = SparseSiTU(layer.mlp.source, arm)
            for key in ("qkv_proj", "out_proj"):
                attn = layer.self_attn
                setattr(attn, key, Projection(getattr(attn, key), arm, stack=True))

    step, model, _, meta = make_training_step(
        args,
        ref["seed"],
        ids,
        configure=configure,
        optimizer_factory=HiddenMuon if muon else None,
        grad_clip=ref["optim_recipe"]["clip"],
    )
    for k in ("init_hash", "train_hash", "params", "torch", "device"):
        if meta[k] != ref[k]:
            raise ValueError(k)
    if (
        model.layers[0].mlp.metadata() != ref["experts"]
        or ref["prenorm"] != "rms"
        or not ref["qk_norm"]
        or ref["sink"]
        or "out_proj_schedule" in ref
    ):
        raise ValueError("Unsupported recipe")
    marks = [
        [torch.cuda.Event(enable_timing=True) for _ in range(7)] for _ in range(100)
    ]
    for row in marks:
        for marker in row:
            marker.record()
    for i in range(10):
        step(ids[i])
    torch.cuda.synchronize()
    cache = [prepare.cache_info(), _compile.cache_info()]
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for i, events in enumerate(marks, 10):
        events[0].record()
        it = iter(events[1:])
        losses.append(step(ids[i], mark=lambda _, it=it: next(it).record())[0])
    torch.cuda.synchronize()
    if not torch.stack(losses).isfinite().all():
        raise ValueError("nonfinite loss")
    counts = {}
    for name, before, after in zip(
        ("factory", "launch"),
        cache,
        (prepare.cache_info(), _compile.cache_info()),
        strict=True,
    ):
        counts[name] = {
            "hits": after.hits - before.hits,
            "misses": after.misses - before.misses,
        }
    timing = {
        k: [r[i].elapsed_time(r[i + 1]) for r in marks] for i, k in enumerate(PHASES)
    }
    timing["update"] = [r[0].elapsed_time(r[-1]) for r in marks]
    return {
        "precision": arm,
        "optimizer": ref["optimizer"],
        "init_hash": meta["init_hash"],
        "train_hash": meta["train_hash"],
        "seed": ref["seed"],
        "cache": counts,
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "warmup": 10,
        "samples": 100,
        "ms": timing,
        "median_p95_p99_ms": {
            k: np.percentile(v, [50, 95, 99]).tolist() for k, v in timing.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--also", nargs=2, type=Path, metavar=("REFERENCE", "OUTPUT"))
    p.add_argument(
        "--tokens", default="training_data/tinystories-train-00000.byte_tokens.npy"
    )
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args = p.parse_args()
    pairs = [(args.reference, args.output)]
    if args.also:
        pairs.append(tuple(args.also))
    for args.reference, args.output in pairs:
        gc.collect()
        result = profile(args)
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        print(result["cache"], result["median_p95_p99_ms"], flush=True)
