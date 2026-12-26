"""Offline and device screen for fixed-scale 4/6 projection preparation.

The original PairPack owns the 128x128 swizzle, one half of a 16-value
scale group per lane. No shared memory. Restrict this variant to BF16
inputs with X and W outer powers of two.
"""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.eden_projection import PairPack


@dataclass(frozen=True)
class FastPack(PairPack):
    variant: str

    def __post_init__(self):
        if not self.fixed or self.variant not in ("scale", "rcp", "bf"):
            raise ValueError("Expected fixed-scale projection candidate")

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        # For BF16 peaks this rounds to the same E4M3 grid. Scale codes
        # are clamped to 8..126, so rebiasing the exponent is sufficient.
        s6 = self._e4m3_scale(peak * (Float32(1 / 6) / outer))
        s4 = self._e4m3_scale(peak * (Float32(1 / 4) / outer))
        c6 = s6.bitcast(Uint8)
        c4 = s4.bitcast(Uint8)
        off = outer.bitcast(Int32) - Int32(7 << 23)
        f6 = (off + (Int32(c6) << 20)).bitcast(Float32)
        f4 = (off + (Int32(c4) << 20)).bitcast(Float32)
        e6, word = self._candidate(values, f6, False)
        e4, alt = self._candidate(values, f4, False)
        scale = c6
        if e4 < e6:
            scale, word = c4, alt
        return word, scale

    @cute.jit
    def _local_candidate(self, values, factor):
        if cutlass.const_expr(self.variant == "scale"):
            inv = Float32(1) / factor
        else:
            inv = nvvm.inline_ptx_hl(
                "{.reg .f32 r, delta, nr; rcp.approx.f32 r, {$r0}; "
                "neg.f32 nr, r; fma.rn.f32 delta, nr, {$r0}, 0f3F800000; "
                "fma.rn.f32 {$w0}, delta, r, r;}",
                write_only_types=[Float32],
                read_only_args=[factor],
            )
        word = Int32(0)
        loss = Float32(0)
        for j in cutlass.range_constexpr(4):
            a, b = values[2 * j], values[2 * j + 1]
            pair = Int32(self._quantize_pair(a * inv, b * inv))
            word |= (pair & 255) << (8 * j)
            if cutlass.const_expr(self.variant == "bf"):
                bits = nvvm.inline_ptx_hl(
                    "{.reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, {$r0}; "
                    "cvt.rn.bf16x2.e2m1x2 {$w0}, b0;}",
                    write_only_types=[Uint32],
                    read_only_args=[pair],
                )
                u = (bits << 16).bitcast(Float32)
                v = (bits & Uint32(0xFFFF0000)).bitcast(Float32)
            else:
                u, v = self._decode_native_pair(pair)
            da, db = a - u * factor, b - v * factor
            loss += da * da + db * db
        return loss, word


def scale_check():
    """All finite nonnegative BF16 peaks and all legal normal E4M3 scales."""
    import torch

    peaks = (
        torch.arange(0x7F80, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .float()
    )
    codes = torch.arange(8, 127, dtype=torch.uint8)
    scales = codes.view(torch.float8_e4m3fn).float()
    for outer in (1 / 128, 1 / 1024):
        for grid in (4, 6):
            old = peaks / (grid * outer)
            new = peaks * torch.tensor((1 / grid) / outer)

            def encode(v):
                return v.clamp(0.015625, 448).to(torch.float8_e4m3fn).view(torch.uint8)

            torch.testing.assert_close(encode(new), encode(old), rtol=0, atol=0)
        bits = torch.tensor(outer).view(torch.int32) - (7 << 23) + (codes.int() << 20)
        torch.testing.assert_close(
            bits.view(torch.float32), scales * outer, rtol=0, atol=0
        )
    return {"distinct_peaks": len(peaks), "normal_scales": len(codes), "factors": 2}


def exercise(m, n, d):
    from random import Random
    from statistics import median

    import torch

    from rtx.experimental_eden_projection import _pack_pair_fake
    from rtx.kernels.mxfp8_saved import launch

    def data(rows):
        return torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")

    x, w = data(m), data(n)
    empty = x.new_empty(0, dtype=torch.float32)
    graphs, output = {}, {}
    for key in ("base", "scale", "rcp", "bf"):
        op = PairPack(d, True) if key == "base" else FastPack(d, True, key)
        out = _pack_pair_fake(x, w, empty, True)
        output[key] = out
        launch(op, m, n, x, w, out[-1], *out[:4])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch(op, m, n, x, w, out[-1], *out[:4])
        graphs[key] = graph

    def check():
        for k, g in graphs.items():
            g.replay()
            for a, b in zip(output[k], output["base"], strict=True):
                torch.testing.assert_close(
                    a.view(torch.uint8), b.view(torch.uint8), atol=0, rtol=0
                )

    # Hit every finite BF16 peak as a group maximum in both operands.
    # Include zero groups, rounding boundaries, scale clamps and signed zeros.
    p = torch.arange(0x7F80, dtype=torch.int32).short().view(torch.bfloat16).cuda()
    for chunk in p.split(min(m, n) * d // 16):
        for t in (x, w):
            t.zero_()
            block = t.view(-1, 16)[: chunk.numel()]
            block[:, 0].copy_(chunk)
            block[:, 1].copy_(-chunk)
            block[:, 2:] = chunk[:, None] * torch.linspace(-1, 1, 14, device="cuda")
        check()
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        x.normal_()
        w.normal_(0, 0.02)
        check()
    # Time replay batches, discarding four rounds of warmup.
    rng = Random(1801)
    times = {k: [] for k in graphs}
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for index in range(20):
        for key in rng.sample(list(graphs), len(graphs)):
            g = graphs[key]
            start.record()
            for _ in range(96):
                g.replay()
            stop.record()
            stop.synchronize()
            if index >= 4:
                times[key].append(start.elapsed_time(stop) * 1000 / 96)
    med = {k: median(v) for k, v in times.items()}
    print((m, n, d), med, flush=True)
    return {"shape": [m, n, d], "us": times, "median_us": med}


def main():
    import argparse
    import json
    from pathlib import Path

    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    doc = {
        "checks": scale_check(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in (
            (4096, 512, 512),
            (4096, 1536, 512),
            (8192, 768, 768),
            (16384, 768, 768),
        ):
            doc["rows"].append(exercise(*shape))
            a.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
