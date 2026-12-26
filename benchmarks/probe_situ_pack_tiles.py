"""Screen exact dual H128 weight layouts under changing cache residency."""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _square_weights_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_square_weights import SquareWeights

from .compare_situ_mx import inputs
from .compare_situ_step import schedules


@dataclass(frozen=True)
class Tile(SquareWeights):
    height: int = 64
    load: str = "normal"
    stream: bool = False
    permute: bool = True
    order: str = "normal"

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m * k // (self.height * 64), 1, 1),
            block=(self.height * 8, 1, 1),
            stream=stream,
        )

    @cute.jit
    def encode(self, x, outer, r0, c0, wid, lane):
        if cutlass.const_expr(self.load == "normal"):
            return self.encode_tile(x, outer, r0, c0, wid, lane)
        else:
            row = r0 + wid // 4 * 16 + lane % 16
            col = c0 + wid % 4 * 16 + lane // 16 * 8
            inst = "ld.global.cs.v4.b32"
            if cutlass.const_expr(self.load == "line"):
                inst = "ld.global.L2::128B.v4.b32"
            bits = nvvm.inline_ptx_hl(
                inst + " { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Uint32] * 4,
                read_only_args=[x.iterator + row * self.width + col],
            )
            v = cute.make_rmem_tensor(8, Float32)
            for j in cutlass.range_constexpr(4):
                v[2 * j] = Float32(Uint16(bits[j]).bitcast(BFloat16))
                v[2 * j + 1] = Float32(Uint16(bits[j] >> 16).bitcast(BFloat16))
            return self.encode46(v, outer[0], True)

    @cute.kernel
    def kernel(self, x, args):
        outer, forward, sf, backward, sb = args
        lane = cute.arch.lane_idx()
        k, m = self.width, self.rows
        tid = cute.arch.thread_idx()[0]
        wid = tid // 32
        block = cute.arch.block_idx()[0]
        rows = x.shape[0] // k
        if cutlass.const_expr(self.order == "reverse"):
            block = rows * k // (self.height * 64) - 1 - block
        r0 = block // (k // 64) * self.height
        c0 = block % (k // 64) * 64
        if cutlass.const_expr(self.order == "square"):
            # Group both output layouts within each 128x128 tile.
            tile = block // (256 // self.height)
            r0 = (
                tile // (k // 128) * 128
                + (block // 2) % (128 // self.height) * self.height
            )
            c0 = tile % (k // 128) * 128 + block % 2 * 64
        word, scale = self.encode(x, outer, r0, c0, wid, lane)
        packed = Uint32(word)
        for j in cutlass.range_constexpr(3):
            distance = 1 << j
            other = cute.arch.shuffle_sync_bfly(packed, distance)
            if cutlass.const_expr(j and self.permute):
                sel = Uint32(0x6240)
                if cutlass.const_expr(j == 1):
                    if lane & distance:
                        sel = Uint32(0x3715)
                else:
                    sel = Uint32(0x5410)
                    if lane & distance:
                        sel = Uint32(0x3276)
                packed = nvvm.inline_ptx_hl(
                    "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
                    write_only_types=[Uint32],
                    read_only_args=[packed, other, sel],
                )
            else:
                mask = Uint32(0x0F0F0F0F)
                if cutlass.const_expr(j == 1):
                    mask = Uint32(0x00FF00FF)
                if cutlass.const_expr(j == 2):
                    mask = Uint32(0x0000FFFF)
                if lane & distance:
                    packed = (packed & ~mask) | ((other >> (distance * 4)) & mask)
                else:
                    packed = (packed & mask) | ((other & mask) << (distance * 4))
        alloc = cutlass.memory.SmemAllocator()
        space = alloc.allocate_tensor(
            Uint32,
            cute.make_layout(
                (2, self.height // 4, 32), stride=(self.height * 8, 32, 1)
            ),
        )
        sc = alloc.allocate_tensor(Uint32, cute.make_layout(self.height // 4))
        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        space[0, wid, lane ^ ((wid % 4) * 4)] = Uint32(word)
        space[1, wid, bw ^ ((wid // 4) * 4)] = packed
        if lane == 0:
            sc[wid] = Uint32(scale)
        cute.arch.sync_threads()
        row, chunk = tid // 8, tid % 8
        part = chunk // 2
        f = space[0, row // 16 * 4 + part, (row % 16 + chunk % 2 * 16) ^ (part * 4)]
        rf = self.forward_row(r0 + row, rows)
        dest = rf * k + c0 + chunk * 8
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[forward.iterator + dest // 2, f],
        )
        col, piece = tid // (self.height // 8), tid % (self.height // 8)
        sub = piece // 2
        b = space[1, sub * 4 + col // 16, (col % 16 + piece % 2 * 16) ^ (sub * 4)]
        off = self.backward_row(r0, c0 + col, rows) * m + r0 % m + piece * 8
        inst = "st.global.u32"
        if cutlass.const_expr(self.stream):
            inst = "st.global.cs.u32"
        nvvm.inline_ptx_hl(
            inst + " [{$r0}], {$r1};", read_only_args=[backward.iterator + off // 2, b]
        )
        if tid < self.height:
            a = Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sc[tid // 16 * 4 + j] << (j * 8)
            at = self.scale_offset(self.forward_row(r0 + tid, rows) * k + c0, k)
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};", read_only_args=[sf.iterator + at, a]
            )
        if tid < 64:
            h = Uint32(0)
            for j in cutlass.range_constexpr(self.height // 16):
                h |= sc[j * 4 + tid // 16] << (j * 8)
            of = self.backward_row(r0, c0 + tid, rows) * m + r0 % m
            st = of // 16
            if cutlass.const_expr(self.native):
                st = self.scale_offset(of, m)
            if cutlass.const_expr(self.height == 64):
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[sb.iterator + st, h],
                )
            else:
                nvvm.inline_ptx_hl(
                    "st.global.u16 [{$r0}], {$r1};",
                    read_only_args=[sb.iterator + st, Uint16(h)],
                )


def options():
    return {
        "base": None,
        "perm": {},
        "short": {"height": 32},
        "short_mask": {"height": 32, "permute": False},
        "line": {"load": "line"},
        "cs": {"load": "cs"},
        "stream": {"stream": True},
        "square": {"order": "square"},
        "reverse": {"order": "reverse"},
        "both": {"load": "cs", "stream": True},
        "line_short": {"load": "line", "height": 32},
        "square_short": {"order": "square", "height": 32},
    }


def make(key, rows, width, gate, native, panel):
    args = (rows, width, gate, native, panel)
    opts = options()[key]
    return SquareWeights(*args) if opts is None else Tile(*args, **opts)


def screen(idx):
    shape, plans = schedules(idx, wide=True)
    work = inputs(shape)
    e = shape[0]
    results = {}
    pressure = torch.zeros(64 * 1024**2, device="cuda")
    for gate in (True, False):
        x = work[0][1 if gate else 2].detach().flatten(0, 1)
        m, k = x.shape
        panel = plans["nv"].dx_panel if gate else plans["nv"].down_panel
        if gate:
            panel = panel or 0
        outer = x.abs().max().float().reshape(1) / 1536
        out = _square_weights_fake(x, outer, e, gate, gate, panel)
        graphs = {}
        for key in options():
            op = make(key, m // e, k, gate, gate, panel)
            for v in out:
                v.view(torch.uint8).fill_(0x5A)
            launch(op, m, k, x, outer, *out)
            if key == "base":
                gold = [v.clone() for v in out]
            else:
                for v, g in zip(out, gold, strict=True):
                    assert torch.equal(v.view(torch.uint8), g.view(torch.uint8)), (
                        idx,
                        gate,
                        key,
                    )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                launch(op, m, k, x, outer, *out)
            graphs[key] = graph
        events = []
        labels = list(graphs)
        rng = random.Random(511)
        times = {key: [[], []] for key in labels}
        for i in range(14):
            rng.shuffle(labels)
            for key in labels:
                graph = graphs[key]
                pressure.add_(1)
                a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                a.record()
                graph.replay()
                b.record()
                for _ in range(12):
                    graph.replay()
                c.record()
                if i >= 2:
                    events.append((key, a, b, c))
        torch.cuda.synchronize()
        for key, a, b, c in events:
            times[key][0].append(a.elapsed_time(b) * 1000)
            times[key][1].append(b.elapsed_time(c) * 1000 / 12)
        results["gate" if gate else "down"] = times
        print(
            shape,
            gate,
            {k: [round(median(c), 2) for c in v] for k, v in times.items()},
            flush=True,
        )
    return {"shape": shape, "times_us": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Use fresh output")
    data = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            data.append(screen(idx))
            a.out.write_text(json.dumps(data, indent=1) + "\n")
