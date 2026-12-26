"""E32 output schedules with exact slot rounding and ordered FP32 reduction."""

from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch import Tensor

from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _check_buffers
from rtx.experimental_situ_moe import _layout
from rtx.fp4 import _packed_fp4_view
from rtx.kernels import mxfp8_moe_token_reduce as reduce
from rtx.kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm
from rtx.kernels.situ_eden import vector_load_ptx

from .situ_axis_pairs import weight_args, weight_op
from .situ_dynamic_pair import PairSeeds, fake

SCHEDULE = ContextVar("dx_tail", default="dw_base_4_128")


TAILS = {0: "fused_b42_-16_170", 5: "row_base_-16_256"}


def base_plan(idx, plan):
    if idx == 0:
        return replace(plan, dy_tile="64x64x128_parallel")
    assert idx == 5
    return replace(plan, overlap_scan="compact_cta")


class FullRow(reduce.TokenReduce):
    """Each lane reads a contiguous 32-byte vector for each of four routes."""

    @cute.kernel
    def kernel(self, source, inverse, weights, extra, out, auxiliary):
        lane = cute.arch.lane_idx()
        token = cute.arch.block_idx()[0] * (self.threads // 32) + cute.arch.warp_idx()
        row = Int32(-1)
        if lane < 4:
            row = Int32(inverse[token, lane])
        accum = cute.make_rmem_tensor(16, Float32)
        accum.fill(Float32(0))
        for i in cutlass.range_constexpr(4):
            r = cute.arch.shuffle_sync(row, i)
            if (r >= 0) & (r < self.e * self.c):
                words = nvvm.inline_ptx_hl(
                    vector_load_ptx(8, "b32", self.evict),
                    write_only_types=[Uint32] * 8,
                    read_only_args=[source.iterator + r * 512 + lane * 16],
                )
                for j in cutlass.range_constexpr(8):
                    accum[2 * j] += Float32(Uint16(words[j]).bitcast(BFloat16))
                    accum[2 * j + 1] += Float32(
                        Uint16(words[j] >> 16).bitcast(BFloat16)
                    )
        data = cute.make_rmem_tensor(8, Uint32)
        for j in cutlass.range_constexpr(8):
            data[j] = nvvm.inline_ptx_hl(
                "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[Uint32],
                read_only_args=[accum[2 * j], accum[2 * j + 1]],
            )
        nvvm.inline_ptx_hl(
            "st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
            read_only_args=[
                out.iterator + token * 512 + lane * 16,
                data[0],
                data[1],
                data[2],
                data[3],
                data[4],
                data[5],
                data[6],
                data[7],
            ],
        )


@lru_cache(maxsize=32)
def reducer(n, c, width, threads):
    if width in (4, 8):
        return reduce.compile_panel_reduce(
            n, 512, 32, c, 4, c, 512, vector=width, threads=threads
        )
    op = FullRow(n, 512, 32, c, 4, threads, "dx", c, 16, 32)
    op.evict = width == -16
    return reduce._compile(op, n, 512, 32, c, 4, c, "dx", 32, 32, 512)


def dx_op(x, routes, layout, width, threads):
    a, b, sa, sb, f = x
    ids, weights, inverse = routes
    n, d, e, c, k, cs = _layout(ids, inverse, 512)
    assert (e, c, k, cs) == (32, n // 8, 4, c) and n in (4096, 8192)
    sf = torch.float8_e4m3fn
    _check_buffers(
        a.device,
        [*x, weights],
        [
            ((e * c, 128), torch.uint8),
            ((e * d, 128), torch.uint8),
            ((e * c, 16), sf),
            ((e * d, 16), sf),
            ((e * c,), torch.float32),
            ((e, c), torch.float32),
        ],
    )
    assert a.device == ids.device and all(t.data_ptr() % 16 == 0 for t in x[:4])
    cfg = pingpong_config(
        fp4=True,
        tile_k=256 if layout == "large" else 128,
        raster="m" if layout == "m" else "n",
        swizzle=2 if layout == "n2" else 1,
    )
    fn = compile_nvfp4_grouped_gemm(
        NVFP4Problem(cs, d, 256),
        cfg,
        experts=e,
        outer_factor_mode="expert_row",
        wide_panel=layout == "wide",
    )

    scratch = a.new_empty((e * c, d), dtype=torch.bfloat16)
    result = a.new_empty((n, d), dtype=torch.bfloat16)
    operands = (
        _packed_fp4_view(a),
        _packed_fp4_view(b),
        sa.view(e * c // 128, 2, 1024),
        sb.view(e * d // 128, 2, 1024),
        scratch,
        f,
    )

    def project():
        fn(*operands)

    def combine():
        red = reducer(n, c, width, threads)
        red(scratch, ids, inverse, weights, scratch, result, weights)

    return project, combine, result, scratch


@torch.library.custom_op("rtx_study::dx_tail", mutates_args=(), device_types="cuda")
def tail(
    x: list[Tensor], w: list[Tensor], routes: list[Tensor], first: bool
) -> list[Tensor]:
    order, layout, width, threads = SCHEDULE.get().split("_")
    if order not in ("dw", "end", "mid", "row", "weight", "fused"):
        raise ValueError("Unknown E32 tail schedule")
    if order != "fused" and (
        int(width) not in (4, 8, 16, -16) or int(threads) not in (64, 128, 256)
    ):
        raise ValueError("Invalid reduction geometry")
    dx, combine, result, scratch = dx_op(x, routes, layout, int(width), int(threads))
    out = x[0].new_empty((8192, 512), dtype=torch.bfloat16)
    if order == "fused":
        from .situ_dx_warps import compile_warps

        args = weight_args(w, out)
        inv = routes[2]
        assert inv.dtype == torch.int64 and inv.is_contiguous()
        c = scratch.shape[0] // 32
        assert w[0].shape[1] * 2 == c and abs(int(width)) in (4, 8, 16)
        fn = compile_warps(c, int(width), int(threads), layout)
        dx()
        fn(*args[:-1], (args[-1], (scratch.view(-1), inv.view(-1), result.view(-1))))
        return [result, out]
    dw = weight_op(w, out)
    if order == "dw":
        dw()
    dx()
    if order in ("row", "weight"):
        _launch_paired(combine, dw, (*w, out), x[0].device, caller_first=order == "row")
    else:
        if order == "mid":
            dw()
        combine()
        if order == "end":
            dw()
    return [result, out]


tail.register_fake(fake)


class TailSeeds(PairSeeds):
    target = torch.ops.rtx_study.dx_tail.default
