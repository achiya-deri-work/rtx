"""Test warp-private K512 MMA loads against the joint pack and cooperative TMA."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.kernels.eden_projection import HandoffPack
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_short_bank import mma, word

from . import probe_projection_warps as probe


@dataclass(frozen=True)
class PanelPack(HandoffPack):
    pack_warps: int
    vector: bool = False
    wide: bool = False
    coalesce: bool = False
    group: int = 0

    @cute.jit
    def pack(self, src, q, s, warp, outer):
        lane = cute.arch.lane_idx()
        # Four rows per warp. Lane l and l^16 quantize a single scale block.
        tile = warp // 4
        row = warp % 4 * 4 + lane % 16 // 4
        if cutlass.const_expr(self.coalesce):
            row = row % 2 + row // 4 * 2 + row // 2 % 2 * 8
        col = lane % 4 * 16 + lane // 16 * 8
        logical = row
        if cutlass.const_expr(self.vector):  # noqa: SIM102
            if outer == Float32(1 / 1024):
                logical = row % 8 // 2 * 4 + row // 8 * 2 + row % 2
        physical = tile // 8 * 16 + logical
        if cutlass.const_expr(self.wide):  # noqa: SIM102
            if outer == Float32(1 / 1024):
                physical = (
                    tile // 16 * 32
                    + row % 8 // 2 * 8
                    + tile // 8 % 2 * 4
                    + row // 8 * 2
                    + row % 2
                )
        at = physical * 512 + tile % 8 * 64 + col
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[src.iterator + at],
        )
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            values[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
        bits, code = self.encode46(values, outer, False)
        dst = (
            tile * 512
            + (row % 8 * 4 + col // 8 % 4) * 16
            + col // 32 * 8
            + row // 8 * 4
        )
        panel = tile // 16 * 8 + tile % 8
        sub = tile // 8 % 2
        if cutlass.const_expr(self.group & 1):
            dst = (
                panel * 1024
                + (row % 8 * 4 + col // 8 % 4) * 32
                + sub * 16
                + col // 32 * 8
                + row // 8 * 4
            )
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};", read_only_args=[q.iterator + dst, bits]
        )
        if lane < 16:
            idx = tile * 64 + row * 4 + col // 16
            if cutlass.const_expr(self.group & 2):
                idx = panel * 128 + row % 8 * 16 + row // 8 * 8 + sub * 4 + col // 16
            s[idx] = code


@cute.jit
def four(ptr):
    return nvvm.inline_ptx_hl(
        "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Uint32] * 4,
        read_only_args=[ptr],
    )


@dataclass(frozen=True)
class WarpProduct:
    mt: int
    nt: int
    warps: int
    unroll: int
    vector: bool
    stripe: int
    wide: bool = False
    group: int = 0

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args).launch(
            grid=(8192 // (self.mt * self.nt * self.warps), 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, x, args):
        w, sx, sw, y = args
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        i, t = lane // 4, lane % 4
        row = (warp // self.stripe) % (256 // self.mt) * self.mt
        col = (
            warp // (self.stripe * (256 // self.mt)) * self.stripe + warp % self.stripe
        ) * self.nt
        acc = cute.make_rmem_tensor((8 * self.nt * self.mt,), Float32)
        acc.fill(0)
        nvvm.griddepcontrol("wait")
        for k in cutlass.range(8, unroll=self.unroll):
            a = cute.make_rmem_tensor((4 * self.mt,), Uint32)
            bvec = cute.make_rmem_tensor((4 * self.nt,), Uint32)
            sa = cute.make_rmem_tensor((self.mt,), Uint32)
            sbvec = cute.make_rmem_tensor((2 * self.nt,), Uint32)
            for operand in cutlass.range_constexpr(2):
                size = self.mt if cutlass.const_expr(operand == 0) else self.nt
                data_ptr = (
                    x.iterator if cutlass.const_expr(operand == 0) else w.iterator
                )
                base_row = row if cutlass.const_expr(operand == 0) else col
                if cutlass.const_expr(self.group & 1):
                    for r in cutlass.range_constexpr(size // 2):
                        ptr = (
                            data_ptr + ((base_row // 2 + r) * 8 + k) * 1024 + lane * 32
                        )
                        vals = nvvm.inline_ptx_hl(
                            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                            write_only_types=[Uint32] * 8,
                            read_only_args=[ptr],
                        )
                        for j in cutlass.range_constexpr(8):
                            if cutlass.const_expr(operand == 0):
                                a[8 * r + j] = vals[j]
                            else:
                                bvec[8 * r + j] = vals[j]
                else:
                    for r in cutlass.range_constexpr(size):
                        data = four(
                            data_ptr + ((base_row + r) * 8 + k) * 512 + lane * 16
                        )
                        for j in cutlass.range_constexpr(4):
                            if cutlass.const_expr(operand == 0):
                                a[4 * r + j] = data[j]
                            else:
                                bvec[4 * r + j] = data[j]
            if cutlass.const_expr(self.group & 2):
                for r in cutlass.range_constexpr(self.mt // 2):
                    ptr = (
                        sx.iterator
                        + ((row // 2 + r) * 8 + k) * 128
                        + i * 16
                        + t % 2 * 8
                    )
                    v0, v1 = nvvm.inline_ptx_hl(
                        "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
                        write_only_types=[Uint32] * 2,
                        read_only_args=[ptr],
                    )
                    sa[2 * r], sa[2 * r + 1] = v0, v1
                for c in cutlass.range_constexpr(self.nt // 2):
                    data = four(sw.iterator + ((col // 2 + c) * 8 + k) * 128 + i * 16)
                    for j in cutlass.range_constexpr(4):
                        sbvec[4 * c + j] = data[j % 2 * 2 + j // 2]
            else:
                for r in cutlass.range_constexpr(self.mt):
                    sa[r] = word(
                        sx.iterator + ((row + r) * 8 + k) * 64 + i * 4 + t % 2 * 32
                    )
                for c in cutlass.range_constexpr(self.nt):
                    for h in cutlass.range_constexpr(2):
                        sbvec[2 * c + h] = word(
                            sw.iterator + ((col + c) * 8 + k) * 64 + i * 4 + 32 * h
                        )
            for c in cutlass.range_constexpr(self.nt):
                for h in cutlass.range_constexpr(2):
                    sb = sbvec[2 * c + h]
                    for r in cutlass.range_constexpr(self.mt):
                        base = (r * self.nt + c) * 8 + h * 4
                        out = mma(
                            a[4 * r],
                            a[4 * r + 1],
                            a[4 * r + 2],
                            a[4 * r + 3],
                            bvec[4 * c + h],
                            bvec[4 * c + h + 2],
                            acc[base],
                            acc[base + 1],
                            acc[base + 2],
                            acc[base + 3],
                            sa[r],
                            sb,
                        )
                        for j in cutlass.range_constexpr(4):
                            acc[base + j] = out[j]
        width = 2 if cutlass.const_expr(self.wide) else 1
        for r in cutlass.range_constexpr(self.mt):
            for c in cutlass.range_constexpr(self.nt // width):
                for p in cutlass.range_constexpr(2):
                    pair = cute.make_rmem_tensor(2 * width, Uint32)
                    for h in cutlass.range_constexpr(2 * width):
                        base = (r * self.nt + c * width) * 8 + h * 4 + p * 2
                        pair[h] = nvvm.inline_ptx_hl(
                            "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                            write_only_types=[Uint32],
                            read_only_args=[
                                acc[base] * Float32(1 / 131072),
                                acc[base + 1] * Float32(1 / 131072),
                            ],
                        )
                    at = ((row + r) * 16 + i + p * 8) * 512 + (col + c * width) * 16
                    if cutlass.const_expr(self.wide):
                        nvvm.inline_ptx_hl(
                            "st.global.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                            read_only_args=[
                                y.iterator + at + t * 8,
                                pair[0],
                                pair[1],
                                pair[2],
                                pair[3],
                            ],
                        )
                    elif cutlass.const_expr(self.vector):
                        nvvm.inline_ptx_hl(
                            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                            read_only_args=[y.iterator + at + t * 4, pair[0], pair[1]],
                        )
                    else:
                        for h in cutlass.range_constexpr(2):
                            nvvm.inline_ptx_hl(
                                "st.global.u32 [{$r0}], {$r1};",
                                read_only_args=[
                                    y.iterator + at + t * 2 + h * 8,
                                    pair[h],
                                ],
                            )


def build(x, w, spec, count):
    if len(spec) == 8:
        graph, buf = probe.default_build(x, w, spec, count)
        graph.buffers = buf
        return graph, (buf[-1],)
    wide, coalesce, warps = spec[6:9] if len(spec) > 6 else (False, False, 8)
    group = spec[9] if len(spec) > 9 else 0
    pack = PanelPack(512, True, warps, bool(spec[4]), wide, coalesce, group)
    product = WarpProduct(*spec[:6], wide, group)
    qx, sx, qw, sw, f = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
    y = torch.empty_like(x)

    def run():
        launch(pack, 4096, 512, x, w, f, qx, sx, qw, sw)
        launch(product, 4096, 512, qx, qw, sx, sw, y)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(count):
            run()
    # Keep all workspace alive across replays.
    graph.buffers = (qx, sx, qw, sw, f)
    return graph, (y,)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--vector", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--local", action="store_true")
    p.add_argument("--store", action="store_true")
    p.add_argument("--group", action="store_true")
    a = p.parse_args()
    shapes = [(2, 2), (2, 4), (4, 2), (4, 4), (1, 4), (4, 1)]
    specs = [
        (m, n, w, u, a.vector, s)
        for m, n in shapes
        for w, u, s in [(4, 2, 1), (4, 8, 4), (2, 4, 2), (8, 4, 4)]
    ]
    if a.local:
        specs = [
            (m, n, w, u, True, s)
            for m, n, w in [
                (4, 2, 8),
                (4, 1, 16),
                (2, 4, 8),
                (2, 2, 16),
                (4, 1, 8),
                (2, 2, 8),
            ]
            for u in (2, 4, 8)
            for s in (1, 2, 4, 8)
        ]
    if a.store:
        specs = [
            (m, n, w, u, True, s, wide, coal, pw)
            for m, n, w, s in [(2, 2, 16, 4), (4, 2, 8, 4), (2, 4, 8, 2)]
            for u in (2, 4, 8)
            for wide in (True, False)
            for coal in (True, False)
            for pw in (4, 8, 16)
        ]
    if a.group:
        specs = [
            (m, n, w, u, True, s, wide, False, pw, group)
            for m, n, w, s in [(2, 2, 16, 4), (4, 2, 8, 4), (2, 4, 8, 2)]
            for u in (2, 4)
            for wide in (True, False)
            for group in (0, 1, 2, 3)
            for pw in (4, 8)
        ]
    with torch.cuda.stream(torch.cuda.Stream()), a.out.open("x") as f:
        json.dump(
            probe.screen(specs[:1] if a.smoke else specs, 8, build),
            f,
            indent=2,
            allow_nan=False,
        )
