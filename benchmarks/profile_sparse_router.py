"""Screen a small set of flat Sinkhorn geometries on one trained layer."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import build, configure, load, sample


def screen(args):
    state, _ = load(args)
    r = build(state, "nvfp4").blocks[3].router
    z, _, _, ids, w, inv, _ = torch.load(
        args.fixture, map_location="cuda", weights_only=True
    )
    z.requires_grad_()
    if args.counters:
        routers = [r, build(state, "nvfp4_wide").blocks[3].router]
        for router in routers:
            for _ in range(3):
                router.transport(z)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for router in routers:
            router.transport(z)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    params = (z, *r.parameters())
    torch.manual_seed(43)
    grad = torch.randn_like(w)
    rows = []
    for shards, groups, threads in [
        (8, 4, 128),
        (16, 4, 128),
        (32, 4, 128),
        (64, 4, 128),
        (128, 4, 128),
        (64, 8, 128),
        (128, 8, 128),
        (64, 4, 256),
        (128, 8, 256),
        (64, 2, 128),
    ]:
        configure(r, shards, groups, threads)

        def fn():
            a, b, c = r(z)
            return a, b, c, *torch.autograd.grad(b, params, grad)

        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            values = fn()
        graph.replay()
        if not rows:
            ref = [t.detach().clone() for t in values]
            assert torch.equal(ids, ref[0]) and torch.equal(inv, ref[2])
        for t in values:
            assert t.isfinite().all()
        ms = [sample(graph.replay, 8) for _ in range(7)]
        row = {
            "shards": shards,
            "groups": groups,
            "threads": threads,
            "ms": ms,
            "different_slots": int((values[0] != ref[0]).sum()),
            "different_inverse": int((values[2] != ref[2]).sum()),
            "max_weight_error": float((values[1].detach() - ref[1]).abs().max()),
            "grad_relative": [
                float(
                    (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)
                )
                for a, b in zip(values[3:], ref[3:], strict=True)
            ],
        }
        print(
            shards,
            groups,
            threads,
            statistics.median(ms),
            row["different_slots"],
            row["max_weight_error"],
            max(row["grad_relative"]),
        )
        rows.append(row)
        args.output.write_text(json.dumps(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--counters", action="store_true")
    with torch.cuda.stream(torch.cuda.Stream()):
        args = p.parse_args()
        if not args.counters and not args.output:
            p.error("Provide --output for the screen")
        screen(args)
