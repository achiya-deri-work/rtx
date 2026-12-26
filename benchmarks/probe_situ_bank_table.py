"""Amortize dynamic H128 4/6 scale and reciprocal computation across squares."""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cutlass
import torch
from cutlass import Float32, Int32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _overlap_square, _overlap_square_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import Peaks, _block_max
from rtx.kernels.situ_overlap import Overlap
from rtx.kernels.situ_square_weights import SquareWeights

from .compare_situ_mx import inputs
from .compare_situ_step import schedules


@dataclass(frozen=True)
class TableWeights(SquareWeights):
    @cute.jit
    def score(self, values, factor, inv):
        loss = Float32(0)
        word = Int32(0)
        for j in cutlass.range_constexpr(4):
            a, b = values[2 * j], values[2 * j + 1]
            pair = Int32(self._quantize_pair(a * inv, b * inv))
            word |= (pair & 255) << (8 * j)
            u, v = self._decode_native_pair(pair)
            da, db = a - u * factor, b - v * factor
            loss += da * da + db * db
        for i in cutlass.range_constexpr(5):
            loss += cute.arch.shuffle_sync_bfly(loss, 1 << i)
        return loss, word

    @cute.jit
    def encode_tile(self, x, outer, r0, c0, wid, lane):
        from_origin = outer[0].bitcast(Int32)
        row = r0 + wid // 4 * 16 + lane % 16
        col = c0 + wid % 4 * 16 + lane // 16 * 8
        bits = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Int32] * 4,
            read_only_args=[x.iterator + row * self.width + col],
        )
        v = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            v[2 * j] = (bits[j] << 16).bitcast(Float32)
            v[2 * j + 1] = (bits[j] & Int32(-65536)).bitcast(Float32)
        code = self._peak(v, True).bitcast(Int32) >> 16
        offset = cutlass.max(0, cutlass.min(2047, code - from_origin))
        s6, s4, inv6, inv4 = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Float32] * 4,
            read_only_args=[outer.iterator + 4 + 4 * offset],
        )
        e6, word = self.score(v, s6 * outer[1], inv6)
        e4, alt = self.score(v, s4 * outer[1], inv4)
        scale = s6
        if e4 < e6:
            word, scale = alt, s4
        return word, Uint8((scale.bitcast(Int32) >> 20) - 960)


@dataclass(frozen=True)
class TableOverlap(Overlap):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        g, d, r, f, p = args[:5]
        self.scan(x, g, d, r, p).launch(
            grid=(self.first_count // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.build(p, f, args[5 if self.first_gate else 10], True).launch(
            grid=(8, 1, 1), block=(256, 1, 1), stream=stream
        )
        self.overlap(x, args).launch(
            grid=(self.mixed + self.packs, 1, 1), block=(512, 1, 1), stream=stream
        )
        self.build(p, f, args[10 if self.first_gate else 5], False).launch(
            grid=(9, 1, 1), block=(256, 1, 1), stream=stream
        )
        if cutlass.const_expr(self.first_gate):
            self.down.kernel(d, args[10:15]).launch(
                grid=(self.n * self.chunk // 4096, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )
        else:
            self.gate.kernel(g, args[5:10]).launch(
                grid=(2 * self.n * self.chunk // 4096, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def build(self, p, f, table, first: cutlass.Constexpr):
        start = self.tokens + (0 if first else self.first_count)
        end = start + (self.first_count if first else self.second_count)
        slot = 1 if self.first_gate == first else 3
        bid = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lo, hi = Int32(start), Int32(end)
        if bid == 8:
            lo, hi = Int32(0), Int32(self.tokens)
        peak = cute.arch.fmax(
            _block_max(p, lo, hi).bitcast(Float32), Float32(1e-20), nan=True
        )
        outer = peak * Float32(1 / 1536)
        if bid == 8:
            if tid == 0:
                f[0] = outer
                f[2] = Float32(1 / 16)
        else:
            idx = bid * 256 + tid
            origin = (peak.bitcast(Int32) >> 16) - 2047
            if idx == 0:
                table[0] = origin.bitcast(Float32)
                table[1] = outer
                f[slot] = outer
            local = ((origin + idx) << 16).bitcast(Float32)
            s6 = self.gate._e4m3_scale(local / (Float32(6) * outer)).to(Float32)
            s4 = self.gate._e4m3_scale(local / (Float32(4) * outer)).to(Float32)
            inv6 = Float32(1) / (s6 * outer)
            inv4 = Float32(1) / (s4 * outer)
            nvvm.inline_ptx_hl(
                "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[table.iterator + 4 + 4 * idx, s6, s4, inv6, inv4],
            )


def prepare(x, g, w, dx, panel, first, late, chunk, compiled, fixed=False):
    if not late or fixed or any(t.data_ptr() % 16 for t in (x, g, w)):
        raise ValueError("Expected aligned dynamic inputs and late X")
    e, d, h = w.shape
    n = x.shape[0]
    out = _overlap_square_fake(x, g, w, dx, panel, first, late, chunk, compiled)
    r, f = out[:2]
    op = TableOverlap(
        TableWeights(256, d, True, True, dx),
        TableWeights(d, 128, False, True, panel),
        Peaks(d, h, e * d, 0.5, compiled, True, e),
        n,
        first,
        late,
        chunk,
    )
    p = f.new_empty(n + 3 * op.n)
    tables = f.new_empty((2, 8196))
    launch(op, n, d, x, g, w, r, f, p, tables[0], *out[2:6], tables[1], *out[6:])
    return out


def whichtest(idx):
    shape, plans = schedules(idx, wide=True)
    row = next(
        r
        for r in json.loads(Path("docs/nvfp4_goal/overlap/or0.json").read_text())
        if r["shape"] == list(shape)
    )
    if json.loads(json.dumps(plans["mx"].to_dict())) != row["mx"]:
        raise ValueError("Changed MX schedule")
    return shape, row["nv"], plans["mx"]


def screen(idx, challenger=prepare, label="table"):
    shape, plan, _ = whichtest(idx)
    args, *_ = inputs(shape)
    data = [x.detach() for x in args[:3]]
    a = (*data, plan["dx_panel"] or 0, plan["down_panel"], idx != 3, True, 2048, True)
    graphs = {}
    outputs = {}
    for name, fn in (("base", _overlap_square), (label, challenger)):
        fn(*a)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=torch.cuda.current_stream()):
            outputs[name] = fn(*a)
        graphs[name] = gr
    for i, std in enumerate((0.0, 1e-23, 1e-6, 5.0, 0.02)):
        torch.manual_seed(715 + i)
        for t in data:
            t.normal_(std=std)
        for k, g in graphs.items():
            for t in outputs[k]:
                t.view(torch.uint8).fill_(165 if k == "base" else 90)
            g.replay()
        for j, (u, v) in enumerate(zip(outputs["base"], outputs[label], strict=True)):
            if not torch.equal(u.view(torch.uint8), v.view(torch.uint8)):
                raise ValueError(
                    (
                        idx,
                        i,
                        j,
                        (u.view(torch.uint8) != v.view(torch.uint8)).sum().item(),
                    )
                )
    order = random.Random(907)
    samples = {k: [] for k in graphs}
    for i in range(20):
        for k in order.sample(list(graphs), 2):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(16):
                graphs[k].replay()
            end.record()
            end.synchronize()
            if i >= 4:
                samples[k].append(start.elapsed_time(end) * 1000 / 16)
    print(idx, {k: median(v) for k, v in samples.items()}, flush=True)
    return {"shape": shape, "us": samples}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for i in a.indices:
            rows.append(screen(i))
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
