"""Tune E32 preparation and output schedules with the same training state."""

import argparse
import json
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.kernels import mxfp8_moe_token_reduce as token

from . import compare_situ_publish as pub
from .probe_situ_down_store import variant
from .screen_situ_e32_prefix import case, measure
from .situ_e32_prefix import run


@contextmanager
def consumer(store, width, threads):
    original = token.compile_token_reduce

    def compile_reduce(n, d, e, c, k, nt, kind, cs):
        if kind == "combine":
            return original(n, d, e, c, k, threads, kind, cs, vector_width=width)
        return original(n, d, e, c, k, nt, kind, cs)

    with (
        patch.object(token, "compile_token_reduce", compile_reduce),
        variant(store) if store != "default" else nullcontext(),
    ):
        yield


def sweep(idx, screen):
    shape, plan = case(idx)
    (x, g, w, v), ids, inv, _ = pub.inputs(shape)
    peaks = pub.summaries((g, w))
    best = min(screen["rows"], key=lambda row: row["us"])["config"]

    def layer():
        return run(x, g, w, (ids, v, inv), plan, peaks, **best)

    start = time.perf_counter()
    graphs = {}
    ref = layer().detach().clone()
    rng = random.Random(651)
    rows = []
    for store in (
        "default",
        "full",
        "short",
        "wide",
        "small",
        "free",
        "double",
        "triple",
    ):
        for width, threads in ((4, 128), (8, 128), (8, 256)):
            print(idx, store, width, threads, flush=True)
            with consumer(store, width, threads):
                actual = layer()
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    y = layer()
                graph.replay()
                torch.testing.assert_close(y, ref, rtol=0, atol=0)
            graphs[len(graphs)] = (graph, y)
            rows.append(
                {"store": store, "width": width, "threads": threads, "times": []}
            )
    for i in range(-3, 24):
        for key in rng.sample(list(graphs), len(graphs)):
            us = measure(graphs[key][0])
            if i >= 0:
                rows[key]["times"].append(us)
    for row in rows:
        row["us"] = median(row["times"])
    print(idx, rows[0]["us"], min(r["us"] for r in rows), flush=True)
    return {
        "index": idx,
        "prefix": best,
        "rows": sorted(rows, key=lambda r: r["us"]),
        "seconds": time.perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = json.loads(a.screen.read_text())
    assert data["device"] == str(torch.cuda.get_device_properties(0).uuid)
    if a.out.exists():
        raise FileExistsError(a.out)
    d = {"device": data["device"], "results": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for entry in data["results"]:
            d["results"].append(sweep(entry["index"], entry))
            a.out.write_text(json.dumps(d, indent=2) + "\n")
