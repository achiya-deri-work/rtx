"""D512 SiTU experiment. Change the source for a backward rotation only.

CTA 64x32 -> lane loads 16 consecutive BF16 channels of one logical row
-> signed FP32 shared[row, col XOR mask]. One CTA barrier, no overwrite.
Lane reads one channel across 16 rows -> RHT16 -> 8 E2M1 bytes and one
native scale. The separate gradient-rounding CTAs keep their original RNG.
"""

from dataclasses import dataclass
from unittest.mock import patch

import cutlass
import torch
from cutlass import BFloat16, Float32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch import Tensor

import rtx.experimental_situ_eden as eden
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare
from rtx.kernels.situ_partner_tile import DenseJoint


@dataclass(frozen=True)
class Fresh(DenseJoint):
    raw_w: bool = False
    raw_x: bool = False
    _packed = DenseJoint._transpose64

    @cute.jit
    def _transpose64(
        self, x, args, m, k, block, scratch, first: cutlass.Constexpr = True
    ):
        if cutlass.const_expr(self.raw_w if first else self.raw_x):
            self._direct(x, args, m, k, block, scratch, first)
        else:
            self._packed(x, args, m, k, block, scratch, first)

    @cute.jit
    def _direct(self, x, args, m, k, block, scratch, first: cutlass.Constexpr):
        if cutlass.const_expr(first):
            p = self.first
        else:
            p = self.second
        r, outer, signs, q, s = args[:5]
        c = self.cols
        tid = cute.arch.thread_idx()[0]
        row0 = block // (k // c) * 64
        col0 = block % (k // c) * c
        row = tid // (c // 16)
        col = tid % (c // 16) * 16
        src = row0 + row
        factor = Float32(1)
        if cutlass.const_expr(not first):
            factor = factor / r[src]
        if signs[src % 128] < Float32(0.5):
            factor = -factor
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + src * k + col0 + col],
        )
        mask = (row % (512 // c)) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
        for j in cutlass.range_constexpr(16):
            v = Uint16(words[j // 2] >> (16 * (j % 2))).bitcast(BFloat16).to(Float32)
            scratch[row * c + ((col + j) ^ mask)] = v * factor
        cute.arch.sync_threads()
        col = tid // 4
        row = tid % 4 * 16
        vals = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(16):
            mask = ((row + j) % (512 // c)) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
            vals[j] = scratch[(row + j) * c + (col ^ mask)]
        p.wide_rotate(vals, signs, presigned=True)
        dest = (col0 + col) * m + row0 + row
        s[p.scale_offset(dest, m)] = p.wide_fit(vals, outer[0] * Float32(32), q, dest)


def _outputs(src, r, f, signs, tmp, maximum, draws):
    m, k = src.shape
    if src.dtype == torch.uint8:
        k *= 2
    return [
        *eden._alloc(src, k, m),
        tmp.new_empty(tmp.shape, dtype=torch.float8_e4m3fn),
        f.new_empty(2),
    ]


def _spec(inputs, weight):
    src, r, f, signs, tmp, maximum, draws = inputs
    if src.dtype == torch.uint8:
        if src.data_ptr() % 8:
            raise ValueError("Unaligned packed partner")
        return eden._join_spec(
            *inputs,
            "partner_z_gu" if weight else "partner_z",
            16,
            16,
            True,
            1,
            None,
            0,
            False,
            16,
        )
    eden._check_sm12x(src.device)
    m, k = src.shape
    eden._aligned(m, k)
    eden._aligned(tmp.shape[0], m)
    if src.data_ptr() % 32:
        raise ValueError("Unaligned BF16 source")
    scalar = ((1,), torch.float32)
    shape = (tmp.shape[0], m // 16)
    eden._check_buffers(
        src.device,
        inputs,
        [
            ((m, k), torch.bfloat16),
            scalar if weight else ((m,), torch.float32),
            scalar,
            ((128,), torch.float32),
            (shape, torch.bfloat16),
            scalar,
            (shape, torch.float32),
        ],
    )
    out = _outputs(*inputs)
    p = prepare(
        "partner_z",
        *shape,
        16,
        static_width=k,
        rotation_size=16,
        vpl=16,
        pack_scales=tmp.data_ptr() % 8 == 0 and draws.data_ptr() % 16 == 0,
    )
    return p, m, k, (src, r, f, signs, *out[:2], tmp, maximum, draws, *out[2:]), out


@torch.library.custom_op(
    "rtx_study::dense_source_pair", mutates_args=(), device_types="cuda"
)
def _pair(first: list[Tensor], second: list[Tensor]) -> list[Tensor]:
    if first[0].device != second[0].device:
        raise ValueError("Expected partners on the same GPU")
    a, m, k, u, o = _spec(first, True)
    b, n, h, v, t = _spec(second, False)
    kernel = Fresh(
        a,
        b,
        m,
        k,
        n,
        h,
        32,
        128,
        first[0].dtype == torch.bfloat16,
        second[0].dtype == torch.bfloat16,
    )
    launch(kernel, m, k, *u, *v)
    return [*o, *t]


@_pair.register_fake
def _fake(first, second):
    return [*_outputs(*first), *_outputs(*second)]


_native = eden._join_pair


def _dispatch(
    first,
    second,
    experts,
    kind,
    first_tile,
    second_tile,
    panel=0,
    reverse=False,
    joint_tile="",
):
    if first[0].dtype == torch.uint8 and second[0].dtype == torch.uint8:
        return _native(
            first,
            second,
            experts,
            kind,
            first_tile,
            second_tile,
            panel,
            reverse,
            joint_tile,
        )
    assert joint_tile == "64x32x128" and experts == 1 and not panel and not reverse
    assert kind == "gate_up" or (
        kind == "projection" and second[0].dtype == torch.uint8
    )
    return _pair(first, second)


def study():
    return patch.object(eden, "_join_pair", _dispatch)


class _Capture:
    def save_for_backward(self, *saved):
        self.saved = saved


class _Source(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan, mode):
        capture = _Capture()
        out = eden._SiTU.forward(capture, x, g, w, 0.5, plan, False, None)
        r, pre, aq, sa, fx, bq, sb, fg, wq, sw, fd, *z = capture.saved
        if "x" in mode:
            aq, sa = x, r
        if "w" in mode:
            bq, sb, wq, sw = g, fg, w, fd
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.plan, ctx.dx_panel, ctx.experts, ctx.joint_peaks = plan, 0, 1, True
        ctx.save_for_backward(r, pre, aq, sa, fx, bq, sb, fg, wq, sw, fd, *z)
        return out

    backward = staticmethod(eden._SiTU.backward)


def situ(x, g, w, schedule, mode):
    if mode == "nn":
        return eden.situ_eden(x, g, w, schedule=schedule, rotation_size=16)
    flat, plan = eden._arguments(x, g, w, 0.5, 16, False, schedule)
    assert (
        mode in ("w", "x", "wx")
        and x.requires_grad
        and g.requires_grad
        and w.requires_grad
    )
    assert plan.gate_path == "tma" and plan.adjoint_path in eden._JOINED
    assert (
        plan.joint_tile == "64x32x128"
        and plan.joint_peaks
        and plan.joint_dy
        and plan.batch_draws
        and plan.joint_round
    )
    plan = eden._DenseRotationPlan(
        **{key: getattr(plan, key) for key in eden._DENSE_FIELDS}
    )
    return _Source.apply(flat, g, w, plan, mode).view_as(x)
