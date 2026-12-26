"""Profile the actual 252M TinyStories decoder update, including the optimizer."""

import argparse
import gc
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .train_dense_situ import make_training_step

PHASES = ("forward", "backward", "master_grads", "clip", "adamw", "weight_copy")


def configure(model, args):
    """Diagnostic controls only. AdamW treats every weight identically here."""
    from rtx.routing import RoutingKernelConfig

    for layer in model.layers:
        if args.parallel_router:
            router = layer.mlp.router
            router.config = RoutingKernelConfig(
                qb_backend="native_warp_wide",
                metadata_backend="cute",
                quota_cache_items=4,
                quota_threads=256,
                quota_early_exit=True,
                flat_row_backend="warp",
                flat_column_shards_forward=32,
                flat_column_shards_backward=32,
            )
            router.sinkhorn_config = router.config.forward
            router._refresh_selection_spec()
        if args.flat_adamw:
            for key in ("gate_up", "down"):
                bank = torch.nn.Module()
                bank.weight = torch.nn.Parameter(
                    getattr(layer.mlp, key).weight.detach()
                )
                setattr(layer.mlp, key, bank)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("hidden", "fused_mx"))
    p.add_argument("output", type=Path)
    p.add_argument("--capture", choices=("timeline",))
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument(
        "--tokens", default="training_data/tinystories-train-00000.byte_tokens.npy"
    )
    p.add_argument("--flat-adamw", action="store_true")
    p.add_argument("--parallel-router", action="store_true")
    args = p.parse_args()
    if args.samples < 1 or args.warmup < 1:
        p.error("Expected positive counts")
    args.experts = True
    args.expert_count, args.expert_width = 128, 768
    args.batch, args.seq = 16, 512
    args.square_weights = args.mode == "hidden"
    args.rotation_size = 16 if args.square_weights else 128
    args.plans = None
    root = Path("docs/situ_experts/backward/compact")
    args.expert_plan = root / "large_plan.json" if args.square_weights else None
    args.steps = args.samples + args.warmup
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    count = args.steps * args.batch * (args.seq + 1)
    source = np.load(args.tokens, mmap_mode="r")
    ids = torch.as_tensor(source[:count].astype(np.int64), device="cuda").view(
        args.steps, args.batch, -1
    )
    step, model, _, meta = make_training_step(
        args, 711, ids, configure=lambda model: configure(model, args)
    )
    ref = json.loads((root / "paired_large.json").read_text())["arms"][
        "B" if args.square_weights else "A"
    ]
    for field in ("params", "experts", "init_hash", "schedule", "torch", "device"):
        assert meta[field] == ref[field], field
    meta.pop("validation_hash")
    meta.pop("records")
    marks = [
        [torch.cuda.Event(enable_timing=True) for _ in range(len(PHASES) + 1)]
        for _ in range(args.samples)
    ]
    for row in marks:
        for ev in row:
            ev.record()
    losses = [step(ids[i]) for i in range(args.warmup)]
    torch.cuda.synchronize()
    print("warm", args.mode, flush=True)
    mem = [torch.cuda.memory_allocated()]
    torch.cuda.reset_peak_memory_stats()
    timeline = args.capture == "timeline"
    host = []
    if args.capture:
        torch.cuda.cudart().cudaProfilerStart()
    collections = []

    def on_gc(phase, info):
        collections.append((phase, info["generation"], time.perf_counter()))

    gc.callbacks.append(on_gc)
    before = time.perf_counter()
    for i, events in enumerate(marks):
        j = 0

        def advance(name, events=events, i=i):
            nonlocal j
            assert name == PHASES[j]
            if timeline:
                torch.cuda.nvtx.range_pop()
            j += 1
            events[j].record()
            if timeline and j < len(PHASES):
                torch.cuda.nvtx.range_push(f"step{i}/{PHASES[j]}")

        start = time.perf_counter()
        events[0].record()
        if timeline:
            torch.cuda.nvtx.range_push(f"step{i}/{PHASES[0]}")
        losses.append(step(ids[args.warmup + i], advance))
        assert j == len(PHASES)
        host.append((time.perf_counter() - start) * 1000)
        mem.append(torch.cuda.memory_allocated())
    torch.cuda.synchronize()
    wall = time.perf_counter() - before
    gc.callbacks.remove(on_gc)
    if args.capture:
        torch.cuda.cudart().cudaProfilerStop()
    peak = torch.cuda.max_memory_allocated()
    values = torch.stack([torch.stack(pair) for pair in losses])
    assert values.isfinite().all() and all(
        torch.isfinite(t).all() for t in model.parameters()
    )
    times = [
        [a.elapsed_time(b) for a, b in itertools.pairwise(row)]
        + [row[0].elapsed_time(row[-1])]
        for row in marks
    ]
    report = {
        "meta": meta,
        "parallel_router": args.parallel_router,
        "flat_adamw": args.flat_adamw,
        "parameter_tensors": len(list(model.parameters())),
        "capture": args.capture,
        "warmup": args.warmup,
        "loss_norm": values.tolist(),
        "phases": [*PHASES, "total"],
        "ms": times,
        "host_ms": host,
        "gc_events_ms": [
            (phase, generation, (ts - before) * 1000)
            for phase, generation, ts in collections
        ],
        "wall_seconds": wall,
        "peak_bytes": peak,
        "live_bytes": mem,
    }
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    print(args.mode, wall / len(marks) * 1000, peak / 2**30, flush=True)


if __name__ == "__main__":
    main()
