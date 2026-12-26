"""D512 K512 O. Exchange BF16 pairs after applying an exact power-of-two scale."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_turns as turns

lane = turns.lane
live = turns.live
BASE = (0, 1, 16, 2)


class Burst(lane.WarpProjection):
    @cute.jit
    def convert(self, x, y):
        if cutlass.const_expr(self.post):
            # E2M1 * normal E4M3 has lattice spacing at least 2^-10.
            # A 512-term sum and its 2^-17 rescaling both stay well
            # inside BF16's normal range, apart from signed zeros.
            return nvvm.inline_ptx_hl(
                "{.reg .b32 v,s; mov.b32 s, 0x37003700; cvt.rn.bf16x2.f32 v, {$r1}, {$r0}; "
                "mul.rn.bf16x2 {$w0}, v, s;}",
                write_only_types=[Uint32],
                read_only_args=[x, y],
            )
        else:
            return nvvm.inline_ptx_hl(
                "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[Uint32],
                read_only_args=[x * Float32(1 / 131072), y * Float32(1 / 131072)],
            )

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        tid = cute.arch.lane_idx()
        sm = partials.iterator + cute.arch.warp_idx() * 1024
        for batch in cutlass.range_constexpr(8 // self.panels):
            for j in cutlass.range_constexpr(self.panels):
                panel = batch * self.panels + j
                pos = panel // 2 * 16 + panel % 2 * 4
                pairs = cute.make_rmem_tensor(4, Uint32)
                for i in cutlass.range_constexpr(4):
                    p = pos + i % 2 * 2 + i // 2 * 8
                    pairs[i] = self.convert(acc[p], acc[p + 1])
                    if cutlass.const_expr(self.width == 2):
                        row = tile[0] * 128 + coords[p][0]
                        col = tile[1] * 128 + coords[p][1]
                        nvvm.inline_ptx_hl(
                            "st.global.b32 [{$r0}], {$r1};",
                            read_only_args=[
                                out.iterator + row * self.n + col,
                                pairs[i],
                            ],
                        )
                if cutlass.const_expr(self.width != 2):
                    addr = (sm + panel * 128 + (tid ^ ((tid >> 2) & 4)) * 4).toint()
                    nvvm.inline_ptx_hl(
                        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                        read_only_args=[addr, pairs[0], pairs[1], pairs[2], pairs[3]],
                    )
            if cutlass.const_expr(self.width != 2):
                cute.arch.sync_warp()
                for k in cutlass.range_constexpr(self.panels):
                    panel = batch * self.panels + k
                    pos = panel // 2 * 16 + panel % 2 * 4
                    row = tile[0] * 128 + coords[pos][0] - tid // 4
                    col = tile[1] * 128 + coords[pos][1] - tid % 4 * 2
                    base = sm + panel * 128
                    if cutlass.const_expr(self.width == 8):
                        a = self.read_vector(base + (tid ^ ((tid >> 2) & 4)) * 4)
                        ptr = (
                            out.iterator
                            + (row + tid % 16) * self.n
                            + col
                            + tid // 16 * 8
                        )
                        nvvm.inline_ptx_hl(
                            "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                            read_only_args=[ptr, *a],
                        )
                    elif cutlass.const_expr(self.width == 16):
                        if tid < 16:
                            self.store_row(
                                out.iterator + (row + tid) * self.n + col, base, tid
                            )
                    elif cutlass.const_expr(k % 2 == 0):
                        # The two adjacent M fragments are 64 rows apart.
                        ptr = (
                            out.iterator
                            + (row + tid % 16 + tid // 16 * 64) * self.n
                            + col
                        )
                        self.store_row(ptr, base + tid // 16 * 128, tid % 16)

    @cute.jit
    def store_row(self, ptr, base, r):
        a = self.read_vector(base + r * 4)
        b = self.read_vector(base + ((r ^ 4) + 16) * 4)
        nvvm.inline_ptx_hl(
            "st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
            read_only_args=[ptr, *a, *b],
        )


def plans():
    for post in (0, 1):
        for panels in (1, 2, 4, 8):
            for width in (16, 8, 32):
                if width != 32 or panels > 1:
                    yield post, panels, width, 2
        yield post, 1, 2, 2
        for panels, width in [(1, 16), (2, 16), (2, 32), (4, 8)]:
            yield post, panels, width, 1


def build(spec):
    if spec == BASE:
        return FrontPack(512, True), lane.gemm(2)
    post, panels, width, stripe = spec
    cls = type(
        "BurstVariant", (Burst,), {"post": bool(post), "panels": panels, "width": width}
    )
    return FrontPack(512, True), lane.probe.compile_variant(
        4, 2, 2, 64, 64, 2, stripe, 1, kernel=cls, loader_warps=2
    )


def sources():
    p = Path(__file__)
    return {**lane.sources(), p.name: sha256(p.read_bytes()).hexdigest()}


def run(reverse, screen):
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with (
        patch.object(live, "slots", adapter),
        patch.object(live, "capture", lane.capture),
        patch.object(lane, "build", build),
    ):
        if screen:
            return turns.study.compare.run(screen, reverse)
        return live.run(reverse, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--screen", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
