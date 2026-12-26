"""Replay direct-bin quota kernels on the same FP32 repair proposals."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import _routing_hard as hard
from rtx import _routing_reference as ref
from rtx.runtime import load_kernel_symbol


def cases(experts):
    n = 256 * experts
    token = torch.arange(n, device="cuda")
    tie = ref._deterministic_tie_break(n, experts, device="cuda", magnitude=1e-6)
    saved = []
    # Match the early proposal producer. Each round is recorded once.
    original = hard.quota_apply

    def collect(*args):
        saved.append(args[:8])
        return original(*args)

    for _ in range(2):
        scores = torch.randn(n, experts, device="cuda").softmax(1)
        current, loads = hard._initialize_native(scores, 4, 5, "native_warp_fused", 128)
        phase = torch.zeros((), device="cuda", dtype=torch.long)
        for _ in range(12):
            if bool((loads == 1024).all()):
                break
            with patch.object(hard, "quota_apply", collect):
                current, loads, phase = hard._repair_step_fused(
                    scores,
                    tie,
                    current,
                    loads,
                    phase,
                    token,
                    True,
                    4,
                    256,
                    True,
                    "early",
                    True,
                    True,
                    True,
                )
    return saved


def reference(args):
    src, dst, gain, over, under, slots, loads, phase = args
    mask = ref._quota_accept(src, gain, over)
    moved = mask & ref._quota_accept(dst, gain.masked_fill(~mask, -torch.inf), under)
    current = torch.empty_like(slots).scatter_(
        1, slots, torch.where(moved, dst, src).view_as(slots)
    )
    return (
        current,
        torch.bincount(current.flatten(), minlength=loads.numel()),
        phase + 1,
    )


def run(e, reverse):
    from paired_bench import measure

    compile_fn = load_kernel_symbol("routing_quota_cached", "compile_quota_direct_bins")
    args = cases(e)
    assert len(args)
    expected = [reference(batch) for batch in args]
    graphs = {}
    for name, combine, items in (
        ("base", False, 4),
        ("combine", True, 4),
        ("wide", False, 8),
        ("both", True, 8),
    ):
        stages = compile_fn(e * 1024, e, 4, 2048, combine, items)
        with (
            patch.object(hard, "_quota_stride", return_value=2048),
            patch.object(hard, "prepare_quota", return_value=stages),
        ):

            def launch():
                return [hard.quota_apply(*batch, True, 4, 256, True) for batch in args]

            launch()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                output = launch()
            graphs[name] = (graph, output)

    def check():
        for name, (graph, out) in graphs.items():
            graph.replay()
            for j, (v, w) in enumerate(zip(out, expected, strict=True)):
                assert all(torch.equal(x, y) for x, y in zip(v, w, strict=True)), (
                    name,
                    j,
                )

    check()
    trials = {}
    for key in ["both", "wide", "combine"] if reverse else ["combine", "wide", "both"]:
        row = measure(
            graphs["base"][0].replay,
            graphs[key][0].replay,
            repeats=64,
            gap=4,
            metadata={
                "experts": e,
                "rounds": len(args),
                "variant": key,
                "device": str(torch.cuda.get_device_properties(0).uuid),
            },
        )
        print(e, key, row["summary"], flush=True)
        trials[key] = row
        check()
    return {"timing": trials, "surpluses": [int(a[3].sum()) for a in args]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output")
    torch.manual_seed(741)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        data = {e: run(e, a.reverse) for e in ((128, 32) if a.reverse else (32, 128))}
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
