"""D512 SiTU down dW. Vary the packed source and the rotated tensor scale.

Rebuild CTA 64x32 -> 128 lanes each load two aligned 8-pair BF16
vectors from the forward 8x8 tiles -> signed FP32 shared[row,col XOR mask].
One barrier, no overwrites. Each lane reads a column of 16, rotates it
and writes eight E2M1 bytes plus the native scale at the transposed index.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import BFloat16, Float32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch import Tensor

from rtx.kernels.nvfp4_mlp import NVFP4SiTUKernel
from rtx.kernels.situ_eden import FmaGate, Prepare
from rtx.kernels.situ_eden_adjoint import offset

from . import dense_partner_source as base

eden = base.eden
MODES = ("nn", "scale", "z", "both", "full")


class Tight(Prepare):
    """Keep the forward decode at 1/16. Fit and publish backward with 1/4."""

    _finish = Prepare.finish_scales
    _fit = Prepare.wide_fit

    @cute.jit
    def finish_scales(self, args, block):
        self._finish(args, block)
        if block * 128 + cute.arch.thread_idx()[0] == 0:
            args[9][1] = Float32(0.25)

    @cute.jit
    def wide_fit(self, values, outer, q, start):
        return self._fit(values, Float32(0.25), q, start)


@dataclass(frozen=True)
class Down(base.Fresh):
    _tanh = NVFP4SiTUKernel._tanh
    _values = FmaGate._values
    _weight = base.Fresh._direct

    @cute.jit
    def _direct(self, x, args, m, k, block, scratch, first: cutlass.Constexpr):
        if cutlass.const_expr(first):
            self._weight(x, args, m, k, block, scratch, True)
        else:
            self._activation(x, args, m, k, block, scratch)

    @cute.jit
    def _activation(self, pre, args, m, h, block, scratch):
        _, outer, signs, q, s = args[:5]
        p = self.second
        tid = cute.arch.thread_idx()[0]
        row0 = block // (h // 32) * 64
        col0 = block % (h // 32) * 32
        col = tid // 8 % 4 * 8
        for step in cutlass.range_constexpr(2):
            row = tid // 32 * 16 + tid % 8 + step * 8
            at = offset(row0 + row, col0 + col, h)
            words = nvvm.inline_ptx_hl(
                "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                write_only_types=[Uint32] * 8,
                read_only_args=[pre.iterator + at * 2],
            )
            sign = Float32(1)
            if signs[(row0 + row) % 128] < Float32(0.5):
                sign = Float32(-1)
            mask = (row % 16) ^ ((row // 16) * 8)
            for j in cutlass.range_constexpr(8):
                g = Uint16(words[j]).bitcast(BFloat16).to(Float32)
                u = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
                z, _, _ = self._values(g, u)
                scratch[row * 32 + ((col + j) ^ mask)] = z * sign
        cute.arch.sync_threads()
        vals = cute.make_rmem_tensor(16, Float32)
        c = tid // 4
        r = tid % 4 * 16
        for j in cutlass.range_constexpr(16):
            vals[j] = scratch[(r + j) * 32 + (c ^ j ^ ((r // 16) * 8))]
        p.wide_rotate(vals, signs, presigned=True)
        dest = (col0 + c) * m + row0 + r
        s[p.scale_offset(dest, m)] = p.wide_fit(vals, outer[0] * Float32(32), q, dest)


def _out(pre, unused, f, signs, tmp, maximum, draws):
    m, h2 = pre.shape
    return [
        *eden._alloc(pre, h2 // 2, m),
        tmp.new_empty(tmp.shape, dtype=torch.float8_e4m3fn),
        f.new_empty(2),
    ]


def _rebuild(pre, unused, f, signs, tmp, maximum, draws):
    m, h2 = pre.shape
    h = h2 // 2
    eden._aligned(m, h2)
    eden._aligned(m, h)
    eden._aligned(tmp.shape[0], m)
    if pre.data_ptr() % 32:
        raise ValueError("Expected aligned BF16 pairs")
    scalar = ((1,), torch.float32)
    shape = (tmp.shape[0], m // 16)
    eden._check_buffers(
        pre.device,
        [pre, unused, f, signs, tmp, maximum, draws],
        [
            ((m, 2 * h), torch.bfloat16),
            scalar,
            scalar,
            ((128,), torch.float32),
            (shape, torch.bfloat16),
            scalar,
            (shape, torch.float32),
        ],
    )
    out = _out(pre, unused, f, signs, tmp, maximum, draws)
    op = Prepare(
        "partner_z",
        *shape,
        cols=16,
        vpl=16,
        rotation_size=16,
        static_width=h,
        pack_scales=tmp.data_ptr() % 8 == 0 and draws.data_ptr() % 16 == 0,
    )
    return (
        op,
        m,
        h,
        (pre, unused, f, signs, *out[:2], tmp, maximum, draws, *out[2:]),
        out,
    )


@torch.library.custom_op(
    "rtx_study::down_source_pair", mutates_args=(), device_types="cuda"
)
def pair(first: list[Tensor], second: list[Tensor], tight: bool) -> list[Tensor]:
    if first[0].device != second[0].device:
        raise ValueError("Expected both sources on the same GPU")
    eden._check_sm12x(first[0].device)
    if first[0].dtype == torch.uint8:
        if first[0].data_ptr() % 8:
            raise ValueError("Unaligned down weight")
        a, m, k, u, o = eden._join_spec(
            *first, "partner_z", 16, 16, True, 1, None, 0, False, 16
        )
    else:
        a, m, k, u, o = base._spec(first, True)
    rebuild = second[0].dtype == torch.bfloat16
    b, n, h, v, t = _rebuild(*second) if rebuild else base._spec(second, False)
    if tight:
        b = Tight(*b._compile_key)
    kernel = Down(a, b, m, k, n, h, 32, 128, first[0].dtype == torch.bfloat16, rebuild)
    base.launch(kernel, m, k, *u, *v)
    return [*o, *t]


@pair.register_fake
def _fake(first, second, tight):
    second_out = _out if second[0].dtype == torch.bfloat16 else base._outputs
    return [*base._outputs(*first), *second_out(*second)]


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
    if isinstance(joint_tile, tuple):
        joint_tile, policy = joint_tile
        if kind == "projection":
            assert (
                experts == 1 and not panel and not reverse and joint_tile == "64x32x128"
            )
            return pair(first, second, policy != "z")
    return base._dispatch(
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


def study():
    return patch.object(eden, "_join_pair", _dispatch)


class _Source(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan, mode):
        capture = base._Capture()
        out = eden._SiTU.forward(capture, x, g, w, 0.5, plan, False, None)
        r, pre, aq, sa, fx, bq, sb, fg, wq, sw, fd, zq, sz, fz = capture.saved
        if mode == "full":
            aq, sa, bq, sb, wq, sw = x, r, g, fg, w, fd
        if mode != "scale":
            zq, sz = pre, fz
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        params = {key: getattr(plan, key) for key in eden._DENSE_FIELDS}
        params["joint_tile"] = (plan.joint_tile, mode)
        ctx.plan = SimpleNamespace(**params, rotation_size=16)
        ctx.dx_panel, ctx.experts, ctx.joint_peaks = 0, 1, True
        ctx.save_for_backward(r, pre, aq, sa, fx, bq, sb, fg, wq, sw, fd, zq, sz, fz)
        return out

    backward = staticmethod(eden._SiTU.backward)


def situ(x, g, w, schedule, mode):
    if mode in ("nn", "wx"):
        return base.situ(x, g, w, schedule, mode)
    flat, plan = eden._arguments(x, g, w, 0.5, 16, False, schedule)
    assert mode in MODES and x.requires_grad and g.requires_grad and w.requires_grad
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
