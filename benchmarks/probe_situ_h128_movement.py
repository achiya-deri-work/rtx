"""Screen H128 grouped GEMM, scratch and reduction together on randomized packed data."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import _project_panels

from .compare_situ_experts import sample
from .compare_situ_published_model import settings
from .report_situ_h128_batch import check, load


def capture(args, combine, tile, wide, vector, lanes, threads):
    def call():
        return _project_panels(
            *args,
            128,
            tile == 128,
            combine,
            combine,
            wide_dx=wide,
            vector=vector,
            lanes=lanes,
            threads=threads,
        )

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = call()
    graph.replay()
    return graph, result


def inputs(shape, combine):
    e, c, _k, d, h = shape
    (_, _, _, weights), ids, inverse, _ = sample(*shape)
    width = h if combine else 2 * h

    def packed(rows):
        return (
            torch.randint(0, 256, (rows, width // 2), device="cuda", dtype=torch.uint8),
            (torch.rand((rows, width // 16), device="cuda") + 0.5).to(
                torch.float8_e4m3fn
            ),
        )

    a, sa = packed(e * c)
    b, sb = packed(e * d)
    factors = torch.rand(2 if combine else e * c, device="cuda") + 0.5
    return a, b, sa, sb, factors, ids, weights.detach(), inverse


def screen(shape, combine):
    data = inputs(shape, combine)
    kernels = [(128, False)] if combine else [(128, False), (128, True), (256, False)]
    plans = [
        (t, wide, v, l, threads)
        for t, wide in kernels
        for v, l in ((4, 32), (8, 16), (8, 8), (4, 16))
        for threads in (128, 64, 256)
    ]
    graphs, samples = [], [[] for _ in plans]
    for p in plans:
        graph, out = capture(data, combine, *p)
        if not graphs:
            reference = out.clone()
            assert reference.isfinite().all() and reference.any()
        torch.testing.assert_close(out, reference, atol=0, rtol=0)
        graphs.append((graph, out))

    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for trial in range(10):
        order = list(range(len(graphs)))
        if trial % 2:
            order.reverse()
        for j in order:
            graph, out = graphs[j]
            graph.replay()
            start.record()
            for _ in range(16):
                graph.replay()
            end.record()
            end.synchronize()
            if trial >= 2:
                samples[j].append(start.elapsed_time(end) * 1000 / 16)
    rows = [
        {"plan": p, "us": t, "median_us": median(t)}
        for p, t in zip(plans, samples, strict=True)
    ]
    print(
        "combine" if combine else "dx",
        rows[0],
        sorted(rows, key=lambda r: r["median_us"])[:3],
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    settings()
    r = load(a.source)
    if r["tokens"] == 65536:
        from .report_situ_h128_scale import CONTROL, hashes, verify

        ref = load(CONTROL)
        verify("long", r, ref, ref["device"], hashes(65536))
    else:
        check(r, r["experts"], 32768, panel=128)
    assert r["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert r["torch"] == str(torch.__version__)
    result = {k: r[k] for k in ("device", "torch", "bank")}
    result["fields"] = ["tile_k", "wide_dx", "vector", "lanes", "threads"]
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        for key in ("dx", "combine"):
            result[key] = screen(r["bank"], key == "combine")
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")
