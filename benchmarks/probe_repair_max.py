"""Exact movement checks and interleaved early repair selector comparisons."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx import _routing_hard as hard
from rtx import _routing_reference as ref

from .compare_masked_updates import order, paired
from .repair_max import select


def proposal(key, args):
    scores, tie, current, loads = args
    if key == "base":
        return hard.repair_four(scores, tie, current, (1024 - loads).clamp_min(0))
    name, threads = key.split("-")
    return select(*args, int(threads), name != "max", name != "skip")


def cases(e):
    n = e * 256
    token = torch.arange(n, device="cuda")
    tie = ref._deterministic_tie_break(n, e, device="cuda", magnitude=1e-6)
    saved = []
    for std in (0.1, 1.0, 2.0):
        x = (torch.randn(n, e, device="cuda") * std).softmax(1)
        current, loads = hard._initialize_native(x, 4, 5, "native_warp_fused", 128)
        phase = torch.zeros((), device="cuda", dtype=torch.long)
        for _ in range(16):
            if bool((loads == 1024).all()):
                break
            saved.append((x, tie, current, loads))
            current, loads, phase = hard._repair_step_fused(
                x,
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


def run(e, keys, reverse):
    torch.manual_seed(741 + e)
    samples = cases(e)
    assert samples
    graphs = {}
    for key in reversed(keys) if reverse else keys:

        def launch(key=key):
            return [proposal(key, a) for a in samples]

        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = launch()
        graphs[key] = (graph, outputs)

    active = []
    for _, _, current, loads in samples:
        active.append((loads[current] > 1024).any(1))

    def verify():
        for graph, _ in graphs.values():
            graph.replay()
        for k, (_, out) in graphs.items():
            for i, ((a, b), (x, y)) in enumerate(
                zip(out, graphs["base"][1], strict=True)
            ):
                if k == "base" or k.startswith("max"):
                    assert torch.equal(x, a) and torch.equal(y, b), (k, i)
                else:
                    move = active[i][:, None] & y.isfinite()
                    assert torch.equal(move, b.isfinite()), (k, i)
                    assert ((a == x) | ~move).all() and ((b == y) | ~move).all(), (k, i)

    verify()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )

    def measure(k):
        g = graphs[k][0]
        start.record()
        for _ in range(20):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / (20 * len(samples))

    for key in keys:
        measure(key)
    rows = []
    for g in range(4):
        if g:
            time.sleep(4)
        for key in order(keys, g, reverse):
            rows.append({"group": g, "key": key, "event_us": measure(key)})
    verify()
    pairs = {key: paired(rows, "base", key, "event_us") for key in keys}
    for key, pair in pairs.items():
        print(
            e,
            key,
            round(median(r["event_us"] for r in rows if r["key"] == key), 3),
            round(pair["speed"], 4),
            sum(x > 1 for x in pair["groups"]),
            flush=True,
        )
    return {"rows": rows, "pairs": pairs, "active_rows": [int(x.sum()) for x in active]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    keys = ["base", "skip-128", "max-128", "both-128", "both-64", "both-256"]
    if a.out.exists():
        parser.error("Choose a new output")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        results = {
            e: run(e, keys, a.reverse) for e in ((128, 32) if a.reverse else (32, 128))
        }
    with a.out.open("x") as f:
        json.dump(
            {
                "device": str(torch.cuda.get_device_properties(0).uuid),
                "torch": str(torch.__version__),
                "reverse": a.reverse,
                "results": results,
            },
            f,
            allow_nan=False,
        )
