"""Compare the dHidden GEMM through production of both corrected scale tensors."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

import rtx.experimental_situ_eden as ed
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import compile_fused
from rtx.kernels.situ_eden_adjoint import Derivative, compile_hidden

SHAPES = ((2048, 768, 256), (4096, 512, 1280), (8192, 768, 1536), (8192, 1024, 2560))


def screen(m, k, h, study):
    torch.manual_seed(713)

    def rand(*shape, std=1.0):
        return torch.randn(shape, device="cuda").mul_(std).bfloat16()

    x, gu, w, dy = (
        rand(m, k),
        rand(2 * h, k, std=0.02),
        rand(k, h, std=0.02),
        rand(m, k, std=0.01),
    )
    r = ed._equalizer(x, 0.5)
    a = ed._pack(x, r, "input_row")
    b = ed._pack(gu, r.new_ones(2 * h), "input_row")
    down = ed._pack(w, r.new_ones(k), "down_row")
    pre = ed._mm(a, b, 16, "gate_row", r)[0]
    sign, sx, sw = torch.rand((3, 128), device="cuda").unbind()
    q, tmp = ed._prepare(dy, [sign], "dx")
    draws = torch.rand(tmp.shape, device="cuda")
    aux = (r, pre, sx, sw)
    mode = "adjoint_keep" + ("_xor" if k != 1024 else "")

    def joined(layout):
        p, sb, sa, factors = ed._join(
            *down, sign, tmp, tmp.amax().float().reshape(1), draws, layout, 8
        )
        return ed._packed_fp4_view(q), ed._packed_fp4_view(p), sa, sb, factors

    qa, qb, sa, sb, factors = joined("partner_down")
    ref = ed._product(
        q, qb.view(torch.uint8).view(h, k // 2), sa, sb, factors, list(aux), mode, 16
    )
    out = [torch.empty_like(t) for t in ref]
    qx, tx, qw, tw = [t.view(-1) for t in out]

    def fused(name=mode):
        compile_fused(m, h, k, name, 16)(
            qa, qb, sa, sb, qx, (factors, *aux, tx, qw, tw)
        )

    cases = {"fused": fused}
    if study == "refine":
        cases = {
            "wide_bank": lambda: fused("adjoint_keep_v16_bank"),
            "wide_refine": lambda: fused("adjoint_keep_v16_bank_refine"),
        }
    if study == "vec":
        for suffix in ("", "_bank", "_vec", "_bank_vec"):
            name = "adjoint_keep_xor_v16" + suffix
            cases["v16" + suffix] = lambda name=name: fused(name)
    if study == "bank":
        cases["wide"] = lambda: fused(mode + "_v16")
        cases["padded"] = lambda: fused("adjoint_keep_v16")
        cases["xor"] = lambda: fused("adjoint_keep_xor_v16")
        cases["bank"] = lambda: fused("adjoint_keep_xor_v16_bank")
    if study == "ping":
        na, nb, nsa, nsb, nf = joined("partner_z")

        def alternate():
            compile_hidden(m, h, k, True)(
                na,
                nb,
                nsa.view(m // 128, k // 128, 1024),
                nsb.view(h // 128, k // 128, 1024),
                out[0],
                (nf, *aux, tx, qw, tw),
            )

        cases["v16"] = lambda: fused(mode + "_v16")
        cases["ping"] = alternate
    if study == "max":
        peak_x, peak_w = (r.new_empty(m * h // 1024) for _ in range(2))

        def reduced(partial):
            name = mode + "_v16" + ("_max" if partial else "")
            extra = (peak_x, peak_w) if partial else ()
            compile_fused(m, h, k, name, 16)(
                qa, qb, sa, sb, qx, (factors, *aux, tx, qw, tw, *extra)
            )
            return [(t.amax().float()) for t in (extra if partial else (tx, tw))]

        full = reduced(False)
        peak = reduced(True)
        assert all(torch.equal(a, b) for a, b in zip(full, peak, strict=True))
        cases = {"full": lambda: reduced(False), "partial": lambda: reduced(True)}
    if study == "wide":
        for width in (8, 16, 32):
            for suffix in ("", "_pair"):
                name = mode + f"_v{width}" + suffix
                cases[f"v{width}" + suffix] = lambda name=name: fused(name)
    if study in ("split", "strips"):
        na, nb, nsa, nsb, nf = joined("partner_z")
        dz = r.new_empty((m, h))

        def hidden():
            compile_hidden(m, h, k)(
                na,
                nb,
                nsa.view(m // 128, k // 128, 1024),
                nsb.view(h // 128, k // 128, 1024),
                dz,
                nf,
            )

        def derive(op):
            launch(op, m, h, dz, *aux, *out)

        def dual(t):
            hidden()
            derive(Derivative("dual", 128, t))

        def strip(width):
            hidden()
            derive(Derivative("x", width))
            derive(Derivative("w", width))

        cases["hidden"] = hidden
        if study == "strips":

            def both(width, threads, vpl):
                hidden()
                for side in ("x", "w"):
                    derive(Derivative(side, width, threads, vpl))

            for width in (4, 8, 16):
                for threads in (64, 128, 256):
                    for vpl in (4, 8, 16):
                        if width * 128 >= threads * vpl:
                            cases[f"s{width}t{threads}v{vpl}"] = (
                                lambda w=width, t=threads, v=vpl: both(w, t, v)
                            )
        else:
            for t in (512, 256):
                cases[f"dual{t}"] = lambda t=t: dual(t)
            for width in (8, 16, 32, 64):
                cases[f"strip{width}"] = lambda width=width: strip(width)
            for side in ("x", "w"):
                for width in (8, 16, 32, 64):
                    cases[f"{side}{width}"] = lambda side=side, width=width: derive(
                        Derivative(side, width)
                    )
    graphs = {}
    checks = {}
    for name, fn in cases.items():
        for t in out:
            t.zero_()
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graph.replay()
        graphs[name] = graph
        diff = [int((a != b).sum()) for a, b in zip(out, ref, strict=True)]
        if name.startswith("x") and name[1:].isdigit():
            diff = diff[:2]
        if name.startswith("w") and name[1:].isdigit():
            diff = diff[2:]
        if name != "hidden":
            checks[name] = diff
            print(name, diff, flush=True)
            if any(diff):
                raise ValueError(f"mismatched outputs {name} {diff}")
    samples = {key: [] for key in cases}
    for i in range(10):
        for name in list(cases)[:: (-1) ** i]:
            graph = graphs[name]
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(40):
                graph.replay()
            end.record()
            end.synchronize()
            if i >= 2:
                samples[name].append(start.elapsed_time(end) * 25)
    times = {key: round(median(v), 3) for key, v in samples.items()}
    print((m, k, h), times, flush=True)
    return {"shape": [m, k, h], "us": times, "checks": checks, "samples_us": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--study",
        choices=("split", "strips", "wide", "max", "ping", "bank", "vec", "refine"),
        default="split",
    )
    parser.add_argument("--indices", nargs="+", type=int, default=range(4))
    args = parser.parse_args()
    data = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            data.append(screen(*SHAPES[i], args.study))
            args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
