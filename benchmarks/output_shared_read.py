"""Compare a one-read MXFP8/NVFP4 dY pack with independent vector packs.

A pair of adjacent lanes owns one 32-feature dX scale. The original token
transpose still sees unrounded BF16 values before the MS-EDEN correction.
Restricted to the fixed 8192x512 projection plan in this study.
"""

import json

import cutlass
import torch
from cutlass import Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.fp8_bwd import _resolve_partial_bwd_runner
from rtx.kernels.mxfp8_saved import launch, scale_for
from rtx.kernels.mxfp8_saved_dw import exchange
from rtx.kernels.mxfp8_vector_quad import VectorQuad

from . import output_dw_pack as op


@cute.jit
def emit(values, data, scales, start):
    peak = Int32(0)
    for j in cutlass.range_constexpr(16):
        peak = cutlass.max(peak, values[j].bitcast(Int32) & 0x7FFFFFFF)
    peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
    inv, code = scale_for(peak, 0)
    words = cute.make_rmem_tensor(4, Uint32)
    for j in cutlass.range_constexpr(4):
        word = Uint32(0)
        for l in cutlass.range_constexpr(2):
            p = nvvm.inline_ptx_hl(
                "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r1};",
                write_only_types=[Uint16],
                read_only_args=[
                    values[j * 4 + l * 2 + 1] * inv,
                    values[j * 4 + l * 2] * inv,
                ],
            )
            word |= Uint32(p) << (16 * l)
        words[j] = word
    nvvm.inline_ptx_hl(
        "st.global.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[data.iterator + start, words[0], words[1], words[2], words[3]],
    )
    if cute.arch.lane_idx() % 2 == 0:
        r = start // 512
        c = start % 512
        scales[
            (r // 128 * 4 + c // 128) * 512
            + r % 32 * 16
            + r // 32 % 4 * 4
            + c % 128 // 32
        ] = code


class Both(op.ColumnGradient):
    @cute.jit
    def wide_eden(
        self,
        values,
        signs,
        packed,
        tmp,
        start,
        rotate: cutlass.Constexpr = True,
        presigned: cutlass.Constexpr = False,
    ):
        result = Int32(0)
        if cutlass.const_expr(presigned):
            result = op.GuardedDualGradient(True, False).wide_eden(
                values, signs, packed, tmp, start, rotate=False, presigned=True
            )
        else:
            emit(values, packed, tmp, start)
        return result


class Weight(VectorQuad):
    @cute.jit
    def __call__(self, w, args, m: Int32, k: Int32, stream):
        self.pack(w, args).launch(grid=(64, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def pack(self, w, args):
        wt, swt = args
        buf = exchange(4)
        self.tile(w, wt, swt, wt, swt, buf, cute.arch.block_idx()[0], 512, 512, False)


class Independent(VectorQuad):
    @cute.jit
    def __call__(self, w, args, m: Int32, k: Int32, stream):
        self.pack(w, args).launch(grid=(1088, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def pack(self, w, args):
        y, wt, swt, q, s = args
        block = cute.arch.block_idx()[0]
        if block < 64:
            buf = exchange(4)
            self.tile(w, wt, swt, wt, swt, buf, block, 512, 512, False)
        else:
            idx = ((block - 64) * 256 + cute.arch.thread_idx()[0]) * 16
            t = cute.make_rmem_tensor(16, Float32)
            words = nvvm.inline_ptx_hl(
                "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                write_only_types=[Uint32] * 8,
                read_only_args=[y.iterator + idx],
            )
            for j in cutlass.range_constexpr(8):
                t[j * 2] = Uint16(words[j]).bitcast(cutlass.BFloat16).to(Float32)
                t[j * 2 + 1] = (
                    Uint16(words[j] >> 16).bitcast(cutlass.BFloat16).to(Float32)
                )
            emit(t, q, s, idx)


def finish(x, seed, qw, tw, peaks):
    xt, xa = op.direct._alloc(x, 512, 8192)
    aw = tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn)
    fw = peaks.new_empty(2)
    right = op.Seeded(
        op.prepare("partner_z", *tw.shape, pack_scales=True), 256 + tw.numel()
    )
    launch(
        op.ColumnRound(op.RoundBoth(right, right)),
        8192,
        512,
        x,
        xt,
        xa,
        tw,
        peaks[1:],
        seed,
        aw,
        fw,
    )
    return qw, xt, aw, xa, fw


MODES = ("shared", "shared_dw", "vector", "vector_dw")


def run(y, x, w, seed, key, mode):
    if mode not in MODES:
        raise ValueError(mode)
    op.direct._check_buffers(
        y.device,
        [y, x, w, seed],
        [
            ((8192, 512), torch.bfloat16),
            ((8192, 512), torch.bfloat16),
            ((512, 512), torch.bfloat16),
            ((2,), torch.int32),
        ],
    )
    plan = json.loads(key.split(":", 1)[1])["dx"]
    if (
        plan["a_orientation"],
        plan["b_orientation"],
        plan["backend"],
        plan["reduction"],
    ) != ("row", "transpose", "decomposed", "full_fp32") or any(
        (c["scale_rounding"], c["scale_layout"]) != ("infinity", "mma128")
        for c in (plan["quant_a"], plan["quant_b"] or plan["quant_a"])
    ):
        raise ValueError("Expected the 32-element MXFP8 row/transpose schedule")
    runner, _, _, _ = _resolve_partial_bwd_runner(y, x, w, key, "dx")
    q, wt, s, swt = (
        runner.quantized_a,
        runner.quantized_b,
        runner.scales_a,
        runner.scales_b,
    )
    assert (s.shape, swt.shape) == ((64, 4, 512), (4, 4, 512))
    y, x, w = (p if p.data_ptr() % 32 == 0 else p.clone() for p in (y, x, w))
    dx, dw = torch.empty_like(x), torch.empty_like(w)
    if mode.startswith("shared"):
        qw, tw = op.direct._alloc(y, 512, 8192, eden=True)
        peaks = y.new_empty(2, dtype=torch.float32)
        partial = peaks.new_empty(2048)
        launch(Weight(8192, 512, 512), 512, 512, w, wt, swt)
        launch(
            Both(True, False), 8192, 512, y, peaks, peaks, q, s, qw, tw, partial, peaks
        )

        def run_x():
            runner.matmul(dx)

        def run_w():
            op.direct._prepared(*finish(x, seed, qw, tw, peaks), "64x64", dw)()

        live = [x, seed, qw, tw, peaks, dw]
    else:

        def run_x():
            launch(Independent(8192, 512, 512), 512, 512, w, y, wt, swt, q, s)
            runner.matmul(dx)

        def run_w():
            op.direct._prepared(*op.pack(y, x, seed), "64x64", dw)()

        live = [y, x, seed, dw]
    op._launch_paired(
        run_x, run_w, live, y.device, caller_first=not mode.endswith("_dw")
    )
    return dx, dw
