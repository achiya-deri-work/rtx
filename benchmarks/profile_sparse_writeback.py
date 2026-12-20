"""Isolated full-step Nsight capture and allocator measurement for NVFP4 weight packing."""

import argparse
import json
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import load
from benchmarks.sparse_speed import make


def run(args):
    state, batches = load(args, 8)
    trainer = make(
        state,
        batches[-1],
        "compact",
        "nvfp4",
        attention="mxfp8",
        outer_scales="hybrid",
        weight_pack=args.weight_pack,
        rms_pack=args.rms_pack,
        fast_backward=args.fast_backward,
        bf16_residual_grad=args.bf16_residual_grad,
    )
    graph = next(iter(trainer.graphs.values()))[0]

    def step():
        graph.replay()
        trainer.update_graph.replay()

    for _ in range(12):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for _ in range(5):
            step()
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()
    trainer.outer.check()
    stats = {
        "peak": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.max_memory_reserved(),
    }
    args.output.write_text(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    parser.add_argument(
        "--weight-pack", choices=("forward", "writeback"), required=True
    )
    parser.add_argument("--rms-pack", action="store_true")
    parser.add_argument("--fast-backward", action="store_true")
    parser.add_argument("--bf16-residual-grad", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
