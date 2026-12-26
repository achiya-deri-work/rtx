"""Single MXFP8 gate/up GEMM feeding native NVFP4 SiTU down and adjoint."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import cutlass
import torch
from cutlass import BFloat16, Float8E4M3FN, Float8E8M0FNU, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.configs.mxfp8 import MXFP8Problem, MXFP8QuantConfig
from rtx.configs.pingpong import pingpong_config
from rtx.kernels.mxfp8_quant import compile_mxfp8_dual_quant
from rtx.kernels.situ_eden_adjoint import offset
from rtx.kernels.situ_eden_gate import Gate

from . import nvfp4_tail as tail

eden = tail.eden
original = tail.MLP.forward
M, N, K = 4096, 2560, 512


class MXGate(Gate):
    # Four exchanges of 64 rows x 32 columns keep two MXFP8 TMA stages.
    # Even and odd accumulator pairs belong to rows separated by eight.
    glu_scratch_elems = 2 * 64 * 32

    @cute.jit
    def store_glu(self, acc, coords, out, aux, tile, wg, partials):
        q, s = aux
        h = self.n // 2
        scratch = cute.make_tensor(
            partials.iterator + wg * 64 * 32, cute.make_layout((64, 32), stride=(32, 1))
        )
        tid = cute.arch.thread_idx()[0] % 128
        for p in cutlass.range_constexpr(4):
            for j in cutlass.range_constexpr(16):
                i = (p // 2) * 32 + 2 * j + p % 2
                lr, lc = coords[2 * i][0], coords[2 * i][1] // 2
                row, col = tile[0] * 128 + lr, tile[1] * 64 + lc
                gate, up = acc[2 * i], acc[2 * i + 1]
                word = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                    write_only_types=[Uint32],
                    read_only_args=[gate, up],
                )
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[out.iterator + offset(row, col, h) * 2, word],
                )
                z, _, _ = self._values(gate, up)
                r = lr // 16 * 8 + lr % 8
                scratch[r, self.gate_column(r, lc % 32)] = z
            cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)
            sr, sc = tid // 2, tid % 2 * 16
            row = tile[0] * 128 + sr // 8 * 16 + sr % 8 + (p % 2) * 8
            at = row * h + tile[1] * 64 + (p // 2) * 32 + sc
            self._gate_group(scratch, sr, sc, q, s, at, h)
            cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)


@lru_cache(maxsize=2)
def compile_gate(device):
    config = pingpong_config()
    kernel = MXGate(MXFP8Problem(M, N, K), config)
    kernel.save_pre = True

    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def scales(rows):
        return cute.runtime.make_fake_tensor(
            Float8E8M0FNU,
            (rows // 128, K // 128, 512),
            stride=(K // 128 * 512, 512, 1),
            assumed_align=16,
        )

    def vector(t, size):
        return cute.runtime.make_fake_tensor(t, (size,), stride=(1,), assumed_align=4)

    pack = compile_mxfp8_dual_quant(
        M,
        N,
        K,
        MXFP8QuantConfig(scale_layout="mma128", quant_math="fp32", quant_amax="fp32"),
        interleave_weight=True,
    )
    gemm = cute.compile(
        kernel,
        matrix(Float8E4M3FN, M, K),
        matrix(Float8E4M3FN, N, K),
        scales(M),
        scales(N),
        matrix(BFloat16, M, N),
        (
            vector(Uint8, M * N // 4),
            vector(Uint8, M * N // 32),
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
    return pack, gemm


def check(x, gu):
    for t, rows in ((x, M), (gu, N)):
        if (
            t.shape != (rows, K)
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or not t.is_cuda
            or t.device != x.device
        ):
            raise ValueError("Expected contiguous D512 study operands on one GPU")


def outputs(x):
    return x.new_empty((M, N)), *eden._alloc(x, M, N // 2)


@torch.library.custom_op(
    "rtx_study::mx_situ_gate", mutates_args=(), device_types="cuda"
)
def mx_gate(
    x: torch.Tensor, gu: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    check(x, gu)
    if x.data_ptr() % 16 or gu.data_ptr() % 16:
        raise ValueError("Unaligned gate operands")
    with torch.cuda.device(x.device):
        pack, gemm = compile_gate(x.device)
        pre, q, s = outputs(x)
        qx, qw = (t.new_empty(t.shape, dtype=torch.float8_e4m3fn) for t in (x, gu))
        sx, sw = (
            x.new_empty((r // 128, K // 128, 512), dtype=torch.float8_e8m0fnu)
            for r in (M, N)
        )
        pack(x, gu, qx, qw, sx, sw)
        gemm(
            qx,
            qw,
            sx,
            sw,
            pre,
            (q.view(-1), s.view(torch.uint8).view(-1)),
        )
    return pre, q, s


@mx_gate.register_fake
def fake(x, gu):
    check(x, gu)
    return outputs(x)


class Mixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, plan):
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.experts = 1
        ctx.dx_panel = 0
        ctx.plan = plan
        ctx.joint_peaks = True
        r, ones, factors = eden._peaks(x, gu, down, 0.5, torch.compiler.is_compiling())
        rg, rd = ones.split((N, K))
        fx, fg, fz, fd = factors.split(1)
        # Keep these two NVFP4 representations for the original backward only.
        a = (*eden._prepare(x, [fx, r], "linear_native_row"), fx)
        b = (*eden._prepare(gu, [fg, rg], "linear_gu_row"), fg)
        w = (*eden._prepare(down, [fd, rd], "linear_down_row"), fd)
        pre, q, s = mx_gate(x, gu)
        z = (q, s, fz)
        ctx.save_for_backward(r, pre, *a, *b, *w, *z)
        return eden._mm(
            z, w, plan.gate_warps, k128=plan.down_k128, factors=factors[2:]
        )[0]

    @staticmethod
    def backward(ctx, dy):
        dx, dg, dd, *_ = eden._SiTU.backward(ctx, dy)
        return dx, dg, dd, None


def forward(mod, x):
    if mod.mode == "bf16":
        return original(mod, x)
    if mod.mode != "fixed" or mod.precision != "nv":
        raise ValueError("Dense NVFP4 arm required")
    return Mixed.apply(
        x.view(-1, K),
        mod.source.gate_up_proj.weight,
        mod.source.down_proj.weight,
        mod.plan,
    ).view_as(x)


@contextmanager
def policy():
    with patch.object(tail.MLP, "forward", forward):
        yield
