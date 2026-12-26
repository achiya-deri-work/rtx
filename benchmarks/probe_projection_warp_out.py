"""D512 O training, warp-private 16x16 exchange for contiguous BF16 stores."""

import argparse
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from . import compare_projection_bf16 as reference

slots = reference.slots
probe = slots.probe
live = reference.live
BASE = (2, 2, 2, 0, 0, "clamp", 6)


class WarpOut(probe.Cooperative):
    # The same hook as VectorStore. Only the raw pointer of the output
    # descriptor is used. The row stride remains the original self.n.
    glu = True
    glu_scratch_elems = 8 * 8 * 128

    def _setup_groups(self):
        pass

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        lane = cute.arch.lane_idx()
        sm = partials.iterator + cute.arch.warp_idx() * 1024
        for batch in cutlass.range_constexpr(8 // self.panels):
            for k in cutlass.range_constexpr(self.panels):
                panel = batch * self.panels + k
                pos = panel // 2 * 16 + panel % 2 * 4
                pairs = cute.make_rmem_tensor(4, Uint32)
                for j in cutlass.range_constexpr(4):
                    p = pos + j % 2 * 2 + j // 2 * 8
                    pairs[j] = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[
                            acc[p] * Float32(1 / 131072),
                            acc[p + 1] * Float32(1 / 131072),
                        ],
                    )
                # Four m8n8 matrices, low/high rows then low/high columns.
                # Each row consumes four banks. Exchange banks 0:4 and
                # 4:8 for the right-hand matrices to avoid read conflicts.
                addr = (sm + panel * 128 + (lane ^ ((lane >> 2) & 4)) * 4).toint()
                nvvm.inline_ptx_hl(
                    "stmatrix.sync.aligned.m8n8.x4.shared.b16 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                    read_only_args=[addr, pairs[0], pairs[1], pairs[2], pairs[3]],
                )
            cute.arch.sync_warp()
            for k in cutlass.range_constexpr(self.panels):
                panel = batch * self.panels + k
                pos = panel // 2 * 16 + panel % 2 * 4
                row = tile[0] * 128 + coords[pos][0] - lane // 4
                col = tile[1] * 128 + coords[pos][1] - lane % 4 * 2
                if cutlass.const_expr(self.bundle):
                    # The next fragment is 64 rows below this one.
                    if cutlass.const_expr(k % 2 == 0):
                        ptr = (
                            out.iterator
                            + (row + lane % 16 + lane // 16 * 64) * self.n
                            + col
                        )
                        base = sm + (panel + lane // 16) * 128
                        a = self.read_vector(base + lane % 16 * 4)
                        b = self.read_vector(base + ((lane % 16 ^ 4) + 16) * 4)
                        nvvm.inline_ptx_hl(
                            "st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
                            read_only_args=[ptr, *a, *b],
                        )
                elif cutlass.const_expr(self.wide):
                    if lane < 16:
                        ptr = out.iterator + (row + lane) * self.n + col
                        a = self.read_vector(sm + panel * 128 + lane * 4)
                        b = self.read_vector(sm + panel * 128 + ((lane ^ 4) + 16) * 4)
                        nvvm.inline_ptx_hl(
                            "st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
                            read_only_args=[ptr, *a, *b],
                        )
                else:
                    ptr = (
                        out.iterator + (row + lane // 2) * self.n + col + (lane % 2) * 8
                    )
                    a = self.read_vector(
                        sm + panel * 128 + ((lane // 2) ^ (lane % 2 * 20)) * 4
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                        read_only_args=[ptr, *a],
                    )

    @cute.jit
    def read_vector(self, ptr):
        return nvvm.inline_ptx_hl(
            "ld.shared.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[ptr.toint()],
        )


@lru_cache(maxsize=48)
def product(spec):
    stripe, loaders, stages, width, panels = spec
    if not width:
        return slots.compact.product(stripe, loaders)
    assert width in (8, 16) and panels in (1, 2, 4, 8) and stages in (2, 3)
    cls = type(
        f"WarpOut{width}x{panels}",
        (WarpOut,),
        {"wide": width == 16, "panels": panels, "bundle": width == 16 and panels >= 2},
    )
    with (
        patch.object(cute.arch, "setmaxregister_increase", lambda n: None),
        patch.object(cute.arch, "setmaxregister_decrease", lambda n: None),
    ):
        return probe.compile_variant(
            4, 2, stages, 64, 64, 2, stripe, 1, kernel=cls, loader_warps=loaders
        )


def plans():
    yield BASE
    yield (2, 2, 2, 0, 0, "error", 12)
    for v in (8, 16):
        for panels in (1, 2, 4, 8):
            for stripe, loaders, stages in ((2, 2, 2), (1, 1, 2), (2, 2, 3)):
                yield stripe, loaders, stages, v, panels, "error", 12


def build(x, w, spec, copies):
    if len(spec) == 8:
        return probe.default_build(x, w, spec, copies)
    *gemm, style, warps = spec
    return probe.build(
        x, w, reference.native.pack(warps, style), product(tuple(gemm)), copies
    )


def sources():
    return {
        **reference.sources(),
        Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def run(args):
    if args.mode == "check":
        return probe.screen(
            list(plans())[:3] + [(2, 2, 2, 16, 4, "error", 12)], 8, build
        )
    if args.mode == "kernel":
        return probe.screen(list(plans()), 8, build)
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with (
        patch.object(live, "slots", adapter),
        patch.object(live, "capture", reference.capture),
        patch.object(reference, "product", product),
    ):
        if args.mode == "screen":
            return live.run(args.reverse, False)
        return reference.compare.run(args.screen, args.reverse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=("check", "kernel", "screen", "paired"))
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
