"""Measure replay boundaries in the complete matched E128 training comparison."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from . import compare_situ_h128_attention as run
from . import compare_situ_published_model as model


class TimedGraph:
    def __init__(self, graph, count):
        self.graph = graph
        self.events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(count)
        ]
        # Allocate all events outside the measured block.
        for start, stop in self.events:
            start.record()
            stop.record()
        self.index = 0

    def replay(self):
        start, stop = self.events[self.index]
        self.index += 1
        start.record()
        self.graph.replay()
        stop.record()

    def times(self):
        if self.index != len(self.events):
            raise ValueError("Incomplete graph replays")
        elapsed = [s.elapsed_time(e) for s, e in self.events]
        gaps = [
            e.elapsed_time(s)
            for (_, e), (s, _) in zip(self.events[:-1], self.events[1:], strict=True)
        ]
        return elapsed, gaps


def measure(out):
    rows = []

    class Arm(model.Arm):
        def __init__(self, a, key, ids):
            self.arm = key
            super().__init__(a, key, ids)

        def advance(self, count):
            if self.cursor == 0:
                return super().advance(count)
            timer = TimedGraph(self.replay.graph, count)
            with patch.object(self.replay, "graph", timer):
                torch.cuda.current_stream().synchronize()
                start = perf_counter()
                gpu = super().advance(count)
                wall = (perf_counter() - start) * 1000 / count
            graph, gaps = timer.times()
            rows.append(
                {
                    "arm": self.arm,
                    "step": self.cursor,
                    "gpu": gpu,
                    "wall": wall,
                    "graph": graph,
                    "gaps": gaps,
                }
            )
            return gpu

    args = argparse.Namespace(
        experts=128,
        core="packed",
        out=out / "precision.json",
        align_head=True,
        graph_cast=True,
        token_stripe=True,
        share_input="codes",
        dx_panel=128,
        prenorm=None,
    )
    with patch.object(model, "Arm", Arm):
        run.bench(args)
    with (out / "intervals.json").open("x") as f:
        json.dump(rows, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir()
    run.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        measure(a.out)
