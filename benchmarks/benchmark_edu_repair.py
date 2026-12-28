"""Replay exact flat E100 repair on cached training scores or synthetic inputs.

Each optional input is a torch.save list of (plan args including N and E,
CPU FP32 scores, reference IDs, phase count), one record per layer.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import _routing_hard as hard

ARGS = [51200, 100, 4, 5, 64, True, 1024, "native_warp_fused", 256, 4, 256, True]
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def inputs(paths):
    n, e = ARGS[:2]
    if not paths:
        generator = torch.Generator(device="cuda").manual_seed(413)
        for i, scale in enumerate((0.2, 1.0, 3.0)):
            x = torch.randn(n, e, generator=generator, device="cuda")
            yield "synthetic", i, (x * scale).softmax(1), None, None
        return
    for path in paths:
        for i, (args, x, ids, phase) in enumerate(
            torch.load(path, weights_only=True, map_location="cpu")
        ):
            if list(args) != ARGS or x.shape != (n, e) or x.dtype != torch.float32:
                raise ValueError(f"Unexpected router geometry in {path}")
            yield path.stem, i, x.cuda(), ids.cuda(), phase


def capture(x):
    plan = hard.HardRoutingPlan(x, *ARGS[2:])
    plan(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = plan(x)
    graph.replay()
    return plan, graph, out


def benchmark(paths, repeats):
    cases = list(inputs(paths))
    x = cases[0][2].clone()
    with patch.object(hard, "_early_max_threads", return_value=0):
        baseline = capture(x)
    arms = {"A": baseline, "B": capture(x)}
    rows = []
    for tag, layer, scores, expected, phase in cases:
        x.copy_(scores)
        for plan, graph, out in arms.values():
            graph.replay()
            if expected is None:
                expected, phase = out.clone(), plan.phase.item()
            assert torch.equal(out, expected) and phase == plan.phase.item()
            assert (plan.loads == 2048).all()
            assert torch.equal(plan.loads, out.flatten().bincount(minlength=100))
            assert (out.sort(1).values.diff(dim=1) > 0).all()
        ideal = scores.topk(4).values.double().sum()
        mass = scores.gather(1, expected).double().sum() / ideal
        rows.append(
            {"case": tag, "layer": layer, "rounds": phase, "retained_mass": mass.item()}
        )
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for block, order in enumerate(ORDERS):
        if block:
            torch.cuda.synchronize()
            time.sleep(4)
        for arm in arms.values():
            for _ in range(12):
                arm[1].replay()
        for index, key in enumerate(order):
            graph = arms[key][1]
            for case, row in zip(cases, rows, strict=True):
                x.copy_(case[2])
                start.record()
                for _ in range(repeats):
                    graph.replay()
                stop.record()
                stop.synchronize()
                row[f"{key}{block}_{index}_us"] = (
                    start.elapsed_time(stop) * 1000 / repeats
                )
    for row in rows:
        for key in arms:
            row[key] = statistics.mean(v for k, v in row.items() if k.startswith(key))
    for tag in dict.fromkeys(r["case"] for r in rows):
        subset = [r for r in rows if r["case"] == tag]
        a, b = (statistics.mean(r[key] for r in subset) for key in arms)
        print(f"{tag}  {a:.2f} → {b:.2f} µs/layer  {a / b:.3f}×")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        rows = benchmark(args.scores, args.repeats)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
