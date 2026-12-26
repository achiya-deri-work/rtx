"""Compare complete cast and two-layout refresh on each H128 architecture."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_step import _pack, _schedule

from .compare_situ_step import schedules


@torch.no_grad()
def probe(idx):
    shape, plans = schedules(idx)
    e, _, _, d, h = shape
    torch.manual_seed(122)
    masters = [
        torch.randn(*size, device="cuda") * 0.02 for size in ((e, 2 * h, d), (e, d, h))
    ]
    gu, down = weights = [t.bfloat16() for t in masters]
    report = {"shape": shape, "arms": {}}
    for arm, plan in plans.items():
        p = _schedule(gu, down, plan)
        graphs = {}
        outputs = {}

        def run(rounds, p=p):
            if not rounds:
                torch._foreach_copy_(weights, masters)
                return _pack(gu, down, p)
            return _pack(gu, down, p, masters=masters, rounds=rounds)

        for i in (0, 1, 2, 4, 8, 16):
            run(i)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                outputs[i] = run(i)
            graphs[i] = graph
        times = {i: [] for i in graphs}
        rng = random.Random(333)
        for sample in range(13):
            for x in masters:
                x.normal_(std=0.02)
            for i in rng.sample(list(graphs), len(graphs)):
                for a in weights:
                    a.fill_(float("nan"))
                graphs[i].replay()
                for v, w in zip(weights, masters, strict=True):
                    torch.testing.assert_close(v, w.bfloat16(), atol=0, rtol=0)
                s, t = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                s.record()
                for _ in range(12):
                    graphs[i].replay()
                t.record()
                t.synchronize()
                if sample:
                    times[i].append(s.elapsed_time(t) * 1000 / 12)
            for i in list(outputs)[1:]:
                for a, b in zip(outputs[0], outputs[i], strict=True):
                    torch.testing.assert_close(
                        a.view(torch.uint8), b.view(torch.uint8), atol=0, rtol=0
                    )
        print(idx, arm, {k: round(median(v), 2) for k, v in times.items()}, flush=True)
        report["arms"][arm] = times
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(8))
    args = p.parse_args()
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in args.indices:
            rows.append(probe(idx))
            args.output.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
