"""Trace actual alternating forward and backward graphs with their phase events."""

import argparse
import json
import sqlite3
from itertools import groupby
from pathlib import Path

import torch

from . import compare_projection_turns as job
from .report_e32_traces import write


def trace(reverse):
    torch.manual_seed(847)

    def draw(rows, std, grad=True):
        return (
            torch.randn(rows, 512, device="cuda")
            .mul_(std)
            .bfloat16()
            .requires_grad_(grad)
        )

    inputs = [
        (draw(4096, 1), draw(512, 0.02), draw(4096, 0.01, False)) for _ in range(8)
    ]
    order = ["mx", "serial", "early"]
    if reverse:
        order.reverse()
    arms = {key: job.capture(key, inputs, (1, 8)) for key in order}
    cases = [(key, n) for n in ((8, 1) if reverse else (1, 8)) for key in order]
    for n in (1, 8):
        job.depth.check(arms, inputs, n, 839)
    count = 32
    marks = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
        for _ in range(count)
    ]
    for key, n in cases:
        f, b = arms[key][n][:2]
        for a, m, z in marks[:]:
            a.record()
            f.replay()
            m.record()
            b.replay()
            z.record()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    times = []
    for key, n in cases:
        f, b = arms[key][n][:2]
        with torch.cuda.nvtx.range(f"{key}/{n}"):
            for a, m, z in marks:
                a.record()
                f.replay()
                m.record()
                b.replay()
                z.record()
            marks[-1][-1].synchronize()
            times.append(
                [
                    (a.elapsed_time(m) * 1e6, m.elapsed_time(z) * 1e6)
                    for a, m, z in marks
                ]
            )
    torch.cuda.cudart().cudaProfilerStop()
    return {
        "order": cases,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "count": count,
        "ns": times,
    }


def extract(path):
    meta = json.loads(path.read_bytes())
    with sqlite3.connect(
        path.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        kernels = db.execute(
            "SELECT graphId,start,end,gridX,blockX,registersPerThread,value FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id ORDER BY start"
        ).fetchall()
    # Some PyTorch builds launch a separate RNG offset update outside the
    # backward graph. Keep it in the measured interval outside the two spans.
    groups = [list(g) for k, g in groupby(kernels, key=lambda x: x[0]) if k]
    it = iter(groups)
    for (key, n), timings in zip(meta["order"], meta["ns"], strict=True):
        prev = None
        for i, (f_ns, b_ns) in enumerate(timings):
            f, b = next(it), next(it)
            assert len(f) == 2 * n and len(b) > 1
            pack, gemm = {
                "mx": ("MXFP8DualQuant", "MXFP8Gemm"),
                "serial": ("NativePack", "WarpProjection"),
                "early": ("FrontPack", "WarpProjection"),
            }[key]
            assert all(
                pack in a[-1] and gemm in z[-1]
                for a, z in zip(f[::2], f[1::2], strict=True)
            ), [r[-1] for r in f]
            a, z = f[:2]
            yield {
                "arm": key,
                "calls": n,
                "replay": i,
                "pack_ns": a[2] - a[1],
                "overlap_ns": a[2] - z[1],
                "gemm_ns": z[2] - z[1],
                "first_span_ns": z[2] - a[1],
                "f_graph_ns": f[-1][2] - a[1],
                "f_event_ns": f_ns,
                "b_to_f_gap_ns": a[1] - prev if i else "",
                "f_to_b_gap_ns": b[0][1] - f[-1][2],
                "b_graph_ns": b[-1][2] - b[0][1],
                "b_event_ns": b_ns,
                "pack_blocks": a[3],
                "pack_threads": a[4],
                "pack_regs": a[5],
            }
            prev = b[-1][2]
    assert next(it, None) is None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    if a.export:
        write(a.path.with_suffix(".csv"), list(extract(a.path)))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            record = trace(a.reverse)
        with a.path.open("x") as f:
            json.dump(record, f, allow_nan=False)
