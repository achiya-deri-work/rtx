"""Exact code/scale checks and warmed CUDA Graph screens of SiTU joint preparation."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

import rtx.experimental_situ_eden as ed
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare

from .study_situ_adjoint import SHAPES


def study(m, k, h, rounds):
    torch.manual_seed(713)

    def rand(*shape):
        return torch.randn(shape, device="cuda").bfloat16()

    signs = torch.rand(128, device="cuda")
    cases = [
        ("z", m, h, k, "partner_z"),
        ("down", k, h, m, "partner_down"),
        ("gu", 2 * h, k, m, "partner_dw"),
        ("x", m, k, 2 * h, "partner_dw"),
        ("dy", m, k, 0, "dw"),
    ]
    result = {}
    for key, r, c, n, mode in cases:
        if rounds and not n:
            continue
        src = rand(r, c)
        if mode == "dw":
            ref = ed._prepare(src, [signs], "dw", 8)
            out = [torch.empty_like(t) for t in ref]
            args = (src, signs, *out)
            sizes = ()
        else:
            packed = ed._pack(
                src,
                signs.new_ones(r),
                "down_row" if key in ("z", "down") else "input_row",
            )
            tmp = rand(n, r // 16).abs_()
            peak = tmp.amax().float().reshape(1)
            uniforms = torch.rand_like(tmp, dtype=torch.float32)
            ref = ed._join(*packed, signs, tmp, peak, uniforms, mode, 8)
            out = [torch.empty_like(t) for t in ref]
            args = (*packed, signs, *out[:2], tmp, peak, uniforms, *out[2:])
            sizes = tmp.shape
        graphs = {}
        for cols in (16, 32) if rounds else (8, 16, 32):
            options = (
                ((16, False), (16, True))
                if rounds
                else [(v, False) for v in (4, 8, 16) if v <= cols]
            )
            for vpl, packed_scales in options:
                name = f"c{cols}v{vpl}" + ("_p" if packed_scales else "")
                op = prepare(
                    mode, *sizes, cols=cols, vpl=vpl, pack_scales=packed_scales
                )
                for t in out:
                    t.zero_()
                launch(op, r, c, *args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    launch(op, r, c, *args)
                graph.replay()
                diff = [
                    int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
                    for a, b in zip(out, ref, strict=True)
                ]
                if any(diff):
                    raise ValueError((key, name, diff))
                graphs[name] = graph
        samples = {name: [] for name in graphs}
        for i in range(10):
            for name in list(graphs)[:: (-1) ** i]:
                g = graphs[name]
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(96):
                    g.replay()
                end.record()
                end.synchronize()
                if i >= 2:
                    samples[name].append(start.elapsed_time(end) * 1000 / 96)
        us = {a: round(median(v), 3) for a, v in samples.items()}
        print((m, k, h), key, us, flush=True)
        result[key] = {"us": us, "samples_us": samples}
    return {"shape": [m, k, h], "results": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--indices", type=int, nargs="+", default=range(4))
    parser.add_argument("--rounds", action="store_true")
    args = parser.parse_args()
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            rows.append(study(*SHAPES[i], args.rounds))
            args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
