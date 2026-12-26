"""Time register-only paired E4M3 encoding with exact scale decoding."""

import argparse
import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _overlap_square, _scatter
from rtx.kernels import situ_grouped_scatter, situ_square_weights

from .compare_situ_mx import inputs
from .probe_situ_bank_table import whichtest


class Pair:
    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, square)
        p6 = cute.arch.fmax(peak / (Float32(6) * outer), Float32(0.015625), nan=True)
        p4 = cute.arch.fmax(peak / (Float32(4) * outer), Float32(0.015625), nan=True)
        pair = nvvm.inline_ptx_hl(
            "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[Int16],
            read_only_args=[p6, p4],
        )
        c6 = Int32(pair) & 255
        c4 = (Int32(pair) >> 8) & 255
        f6 = (Int32(120 << 23) + (c6 << 20)).bitcast(Float32) * outer
        f4 = (Int32(120 << 23) + (c4 << 20)).bitcast(Float32) * outer
        e6, word = self._candidate(values, f6, square)
        e4, alt = self._candidate(values, f4, square)
        code = c6
        if e4 < e6:
            code, word = c4, alt
        return word, Uint8(code)

    @cute.jit
    def decode(self, packed):
        bits = nvvm.inline_ptx_hl(
            "{.reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, {$r0}; "
            "cvt.rn.bf16x2.e2m1x2 {$w0}, b0;}",
            write_only_types=[Uint32],
            read_only_args=[packed],
        )
        return (bits << 16).bitcast(Float32), (bits & Uint32(0xFFFF0000)).bitcast(
            Float32
        )


@dataclass(frozen=True)
class W(situ_square_weights.SquareWeights):
    encode46 = Pair.encode46


@dataclass(frozen=True)
class WB(W):
    _decode_native_pair = Pair.decode


@dataclass(frozen=True)
class X(situ_grouped_scatter.WarpScatter):
    encode46 = Pair.encode46


@dataclass(frozen=True)
class XB(X):
    _decode_native_pair = Pair.decode


@contextmanager
def replace_ops(w, x):
    weights = {"base": situ_square_weights.SquareWeights, "pair": W, "bf": WB}
    scatter = {"base": situ_grouped_scatter.WarpScatter, "pair": X, "bf": XB}
    with (
        patch.object(situ_square_weights, "SquareWeights", weights[w]),
        patch.object(situ_grouped_scatter, "WarpScatter", scatter[x]),
    ):
        yield


def exercise(idx):
    shape, plan, _ = whichtest(idx)
    args, _, inverse, _ = inputs(shape)
    x, g, w = [a.detach() for a in args[:3]]
    a = (x, g, w, plan["dx_panel"] or 0, plan["down_panel"], idx != 3, True, 2048, True)
    r, f = _overlap_square(*a)[:2]
    graphs = {}
    outputs = {}
    for key in ("base", "pair", "bf"):
        with replace_ops(key, key):
            for part in ("w", "x"):

                def invoke(part=part):
                    if part == "w":
                        return _overlap_square(*a)
                    return _scatter(x, f[:1], r, inverse, True)

                invoke()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=torch.cuda.current_stream()):
                    outputs[part, key] = invoke()
                graphs[part, key] = gr

    for i, std in enumerate((0.0, 1e-23, 1e-6, 5.0, 0.02)):
        torch.manual_seed(652 + i)
        for t in (x, g, w):
            t.normal_(std=std)
        r.copy_(x.float().abs().amax(1).clamp(2**-12, 2**12).sqrt())
        f[0].copy_((x.float().abs().amax(1) / r).amax().clamp_min(1e-20) / 1536)
        for (part, key), gr in graphs.items():
            for out in outputs[part, key]:
                out.view(torch.uint8).fill_(90 if key == "base" else 165)
            gr.replay()
            for j, (u, v) in enumerate(
                zip(outputs[part, key], outputs[part, "base"], strict=True)
            ):
                if not torch.equal(u.view(torch.uint8), v.view(torch.uint8)):
                    raise ValueError(
                        (
                            idx,
                            i,
                            part,
                            key,
                            j,
                            (u.view(torch.uint8) != v.view(torch.uint8)).sum().item(),
                        )
                    )
    x.normal_()
    r.copy_(x.float().abs().amax(1).sqrt())
    f[0].copy_((x.float().abs().amax(1) / r).amax() / 1536)
    rng = random.Random(451)
    samples = {k: {} for k in ("w", "x")}
    for i in range(20):
        for k in rng.sample(list(graphs), len(graphs)):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(24):
                graphs[k].replay()
            end.record()
            end.synchronize()
            if i >= 4:
                samples[k[0]].setdefault(k[1], []).append(
                    start.elapsed_time(end) * 1000 / 24
                )
    print(
        idx,
        {
            p: {k: round(median(s), 3) for k, s in part.items()}
            for p, part in samples.items()
        },
        flush=True,
    )
    return {"shape": shape, "us": samples}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for i in a.indices:
            rows.append(exercise(i))
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
