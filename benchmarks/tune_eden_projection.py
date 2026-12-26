"""Equal candidate-count training projection screen on the measured SM120 bands."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch

from rtx.experimental_eden_projection import eden_projection
from rtx.fp8 import DEFAULT_MXFP8_PREQUANT_CONFIG, MXFP8Problem, mxfp8_linear
from rtx.fp8_bwd import DEFAULT_MXFP8_BWD_CONFIG

from .compare_situ_mx import capture, measure, screen, speed


def schedules(idx, problem):
    # The forward and backward settings are selected as one training plan.
    f = DEFAULT_MXFP8_PREQUANT_CONFIG
    b = DEFAULT_MXFP8_BWD_CONFIG
    if idx:
        f = replace(
            f,
            quant=replace(
                f.quant, load_bits=(32, 64, 64, 32)[idx], quant_store_bits=32
            ),
        )
    if idx == 1:
        b = replace(b, quant_schedule="vector_quad")
    if idx == 2:
        q = replace(b.dx.quant_a, transposed_tile_rows=64, transposed_tile_k=64)
        b = replace(
            b,
            quant_schedule="shared_g_quad",
            dx=replace(b.dx, quant_a=q, quant_b=q),
            dw=replace(b.dw, quant_a=q, quant_b=q),
        )
    if idx == 3:
        b = replace(b, quant_schedule="vector_quad", stream_schedule="single")
    for reason in (f.rejection(problem), b.implementation_rejection(problem)):
        if reason:
            raise ValueError(reason)
    return f, b


def plan(arm, idx, problem, *, compact=False, peaks=False, wide=False):
    if arm == "mx":
        f, b = schedules(idx, problem)

        def op(x, w):
            return mxfp8_linear(
                x, w, autotune=False, dynamic_config=f, backward_config=b
            )

        return op, {"forward": asdict(f), "backward": asdict(b)}
    if peaks or wide:
        cfg = {
            "k128": idx < 2 if wide else True,
            "joint_dy": True,
            "packing": "fixed",
            "join": True,
            "dw_tile": "64x128"
            if wide
            else ("64x128", "64x128", "64x64", "64x64")[idx],
            "fused_peaks": bool(idx % 2),
        }
        return lambda x, w: eden_projection(x, w, **cfg), cfg
    if compact:
        tile = ("", "64x128", "64x64", "64x128")[idx]
        cfg = {
            "k128": True,
            "joint_dy": True,
            "packing": "fixed",
            "dw_tile": tile,
            "join": idx != 3,
        }
        return lambda x, w: eden_projection(x, w, **cfg), cfg
    k128, joint = bool(idx // 2), bool(idx % 2)

    def op(x, w):
        return eden_projection(x, w, k128=k128, packing="fixed", joint_dy=joint)

    return op, {"k128": k128, "joint_dy": joint, "packing": "fixed"}


def compare(m, d, n, *, compact=False, peaks=False, wide=False):
    torch.manual_seed(721)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    problem = MXFP8Problem(m, n, d)
    trials = {a: [] for a in ("mx", "nv")}
    all_graphs = {a: [] for a in trials}
    for i in range(4):
        for arm in ("mx", "nv") if i % 2 == 0 else ("nv", "mx"):
            fn, cfg = plan(arm, i, problem, compact=compact, peaks=peaks, wide=wide)
            start = perf_counter()
            g = capture(fn, (x, w), dy)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            all_graphs[arm].append(g)
            trials[arm].append({"config": cfg, "capture_seconds": elapsed})
    # Screen twice with reversed ordering, with no interleaved compilation.
    timings = []
    for i in range(4):
        for arm in ("mx", "nv"):
            timings.append((arm, i))
    for arm, i in timings + timings[::-1]:
        g = all_graphs[arm][i]
        torch.manual_seed(631)
        ms, scores = screen(g, ref)
        t = trials[arm][i]
        t.setdefault("ms", []).append(ms)
        t["cosine_rel_l2"] = scores
    selected = {
        a: min(range(4), key=lambda i: sum(t[2] for t in trials[a][i]["ms"]))
        for a in trials
    }
    graphs = {a: all_graphs[a][idx] for a, idx in selected.items()}
    print("selected", m, d, n, selected, flush=True)
    pair = measure(graphs, ("mx", "nv"), 12)
    ratios, sp = speed(pair["groups"])
    print("paired", m, d, n, sp, flush=True)
    return dict(
        shape=(m, d, n),
        trials=trials,
        selected=selected,
        ratios=ratios,
        speedup=sp,
        **pair,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--compact", action="store_true")
    group.add_argument("--peaks", action="store_true")
    group.add_argument("--wide", action="store_true")
    a = p.parse_args()
    shapes = [
        (m, d, n)
        for m, d in ((8192, 768), (4096, 512), (8192, 1024))
        for n in (3 * d, d)
    ]
    shapes += [(m, d, d * 3 // 2) for m, d in ((4096, 512), (8192, 768), (8192, 1024))]
    shapes += [(8192, 512, 512), (8192, 512, 1536), (16384, 768, 768)]
    doc = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "rows": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            torch.compiler.reset()
            doc["rows"].append(
                compare(*shapes[idx], compact=a.compact, peaks=a.peaks, wide=a.wide)
            )
            a.output.write_text(json.dumps(doc, allow_nan=False) + "\n")
