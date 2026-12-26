"""Interleave two live SiTU decoders on matched batches, including AdamW."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from .compare_situ_backward import ORDERS
from .train_dense_situ import make_training_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expert-plan", required=True, type=Path)
    parser.add_argument("--expert-count", type=int, default=128)
    parser.add_argument("--expert-width", type=int, default=768)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--seed", type=int, default=711)
    parser.add_argument(
        "--updates", type=int, default=5, help="Updates per timed sample"
    )
    parser.add_argument(
        "--tokens", default="training_data/tinystories-train-00000.byte_tokens.npy"
    )
    parser.add_argument(
        "--profile-stack",
        choices=("compare", "both"),
        help="Compare default and diagnostic NV stacks or use diagnostic stack on both precision arms",
    )
    args = parser.parse_args()
    if args.profile_stack and (
        args.expert_count,
        args.expert_width,
        args.batch,
        args.seq,
    ) != (128, 768, 16, 512):
        parser.error("The profiling controls are for the 252M decoder only")
    if (
        min(args.batch, args.seq, args.updates, args.expert_width) < 1
        or args.expert_count < 4
    ):
        parser.error(
            "Expected positive dimensions, top-4 capacity and at least one update"
        )
    size = args.batch * args.seq
    if (
        size % 128
        or size * 4 % args.expert_count
        or args.expert_width % 128
        or args.expert_width > 1024
    ):
        parser.error(
            "Expected full aligned rows, equal capacity and 128-aligned width <= 1024"
        )
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    warmup = 10
    steps = warmup + sum(order.count("A") for order in ORDERS) * args.updates
    length = steps * args.batch * (args.seq + 1)
    data = np.load(args.tokens, mmap_mode="r")
    if length > len(data):
        parser.error("Insufficient training tokens")
    ids = torch.as_tensor(data[:length].astype(np.int64), device="cuda").view(
        steps, args.batch, args.seq + 1
    )

    arms = {}
    meta = {}
    control = "hidden" if args.profile_stack == "compare" else "fused_mx"
    for label, mode in (("A", control), ("B", "hidden")):
        cfg = argparse.Namespace(**vars(args))
        cfg.mode, cfg.plans, cfg.steps, cfg.experts = mode, None, steps, True
        cfg.square_weights = mode == "hidden"
        cfg.rotation_size = 16 if cfg.square_weights else 128
        if not cfg.square_weights:
            cfg.expert_plan = None
        setup = None
        if args.profile_stack and (label == "B" or args.profile_stack == "both"):
            from .profile_situ_training import configure

            cfg.flat_adamw = cfg.parallel_router = True

            def setup(model, cfg=cfg):
                configure(model, cfg)

        step, _, _, info = make_training_step(cfg, args.seed, ids, configure=setup)
        if args.profile_stack:
            info["parallel_router"] = info["flat_adamw"] = setup is not None
        arms[label] = step
        meta[label] = info
        info.pop("records")
        info.pop("validation_hash")
    for field in ("init_hash", "train_hash", "experts", "params"):
        if meta["A"][field] != meta["B"][field]:
            raise AssertionError(field)

    position = dict.fromkeys(arms, 0)
    states = {key: torch.cuda.get_rng_state() for key in arms}

    def sample(key, n):
        start = position[key]
        torch.cuda.set_rng_state(states[key])
        torch.cuda.synchronize()
        before = time.perf_counter()
        stats = [arms[key](ids[j]) for j in range(start, start + n)]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - before
        states[key] = torch.cuda.get_rng_state()
        position[key] += n
        values = torch.stack([torch.stack(pair) for pair in stats])
        if not values.isfinite().all():
            raise FloatingPointError(f"Invalid step at {start} for {key}")
        return {
            "arm": key,
            "start": start,
            "seconds": seconds,
            "tokens_s": size * n / seconds,
            "loss": float(values[:, 0].mean()),
        }

    for key in arms:
        sample(key, warmup)
    groups = []
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        group = [sample(key, args.updates) for key in order]
        groups.append(group)
        assert position["A"] == position["B"]
        print(i, position, flush=True)
    speed = [
        median(t["seconds"] for t in group if t["arm"] == "B")
        / median(t["seconds"] for t in group if t["arm"] == "A")
        for group in groups
    ]
    throughput = {
        key: median(t["tokens_s"] for group in groups for t in group if t["arm"] == key)
        for key in arms
    }
    assert position["A"] == steps
    report = {
        "arms": meta,
        "warmup": warmup,
        "orders": ORDERS,
        "updates": args.updates,
        "gap_seconds": 4,
        "groups": groups,
        "median_tokens_s": throughput,
        "speedup": 1 / median(speed),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    print(throughput, report["speedup"], flush=True)


if __name__ == "__main__":
    main()
