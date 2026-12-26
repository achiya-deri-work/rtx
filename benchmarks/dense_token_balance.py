"""D512 masked-encoder experiment. Balance only SiTU down dW before RHT16.

A warp loads a 512-channel dY row and its 80 Z scale bytes. Sixteen
warps agree on two maxima. The original dX side keeps the incoming dY.
The transpose in shared memory signs and scales dY for dW. One signed
inverse per token reaches the existing Z transpose in a subsequent launch.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch import Tensor

from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.situ_eden_peaks import GradientPeaks, _warp_max
from rtx.kernels.situ_partner_tile import DenseJoint

from . import dense_partner_source as base

eden = base.eden
MODES = ("nn", "balanced", "early", "late")


@dataclass(frozen=True)
class BalancedDual(DualGradient):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, m, k).launch(
            grid=(m // 16, 1, 1), block=(512, 1, 1), stream=stream
        )
        GradientPeaks().finish(args[6], args[7], m // 16).launch(
            grid=(2, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        sx, sw, qx, tx, qw, tw, partial, _, scales, inverse = args
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        lane = tid % 32
        warp = tid // 32
        row = block * 16 + warp
        start = row * 512 + lane * 16
        smem = cutlass.memory.SmemAllocator()
        rows = smem.allocate_tensor(Int32, cute.make_layout(32))
        scratch = smem.allocate_tensor(Float32, cute.make_layout(8192))
        t = cute.make_rmem_tensor(16, Float32)
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + start],
        )
        zcode = Int32(0)
        if lane < 20:
            at = self.scale_offset(row * 1280 + lane * 64, 1280)
            word = nvvm.inline_ptx_hl(
                "ld.global.u32 {$w0}, [{$r0}];",
                write_only_types=[Uint32],
                read_only_args=[scales.iterator + at],
            )
            for j in cutlass.range_constexpr(4):
                zcode = cutlass.max(zcode, Int32((word >> (8 * j)) & 255))
        peak = Int32(0)
        for j in cutlass.range_constexpr(16):
            val = Uint16(words[j // 2] >> (16 * (j % 2))).bitcast(BFloat16).to(Float32)
            t[j] = val
            peak = cutlass.max(peak, val.bitcast(Int32) & 0x7FFFFFFF)
        y = _warp_max(peak).bitcast(Float32)
        z = Uint8(_warp_max(zcode)).bitcast(Float8E4M3FN).to(Float32)
        if lane == 0:
            rows[warp] = y.bitcast(Int32)
            rows[warp + 16] = z.bitcast(Int32)
        cute.arch.sync_threads()
        ym = _warp_max(rows[lane % 16]).bitcast(Float32)
        zm = _warp_max(rows[16 + lane % 16]).bitcast(Float32)
        yr = cutlass.max(y / cutlass.max(ym, Float32(1e-30)), Float32(1 / 65536))
        zr = cutlass.max(z / cutlass.max(zm, Float32(1e-30)), Float32(1 / 65536))
        ratio = nvvm.inline_ptx_hl(
            "sqrt.rn.f32 {$w0}, {$r0};",
            write_only_types=[Float32],
            read_only_args=[zr / yr],
        )
        f = cutlass.min(cutlass.max(ratio, Float32(1 / 16)), Float32(16))
        if sw[row % 128] < Float32(0.5):
            f = -f
        if lane == 0:
            inverse[row] = Float32(1) / f
        for j in cutlass.range_constexpr(16):
            scratch[warp * 512 + j * 32 + lane] = t[j] * f
        px = self.wide_eden(t, sx, qx, tx, start)
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(16):
            t[j] = scratch[j * 512 + tid]
        pw = self.wide_eden(
            t, sw, qw, tw, (lane * 16 + warp) * m + block * 16, presigned=True
        )
        px, pw = _warp_max(px), _warp_max(pw)
        if lane == 0:
            rows[warp] = px
            rows[warp + 16] = pw
        cute.arch.sync_threads()
        if tid < 64:
            high = _warp_max(rows[16 * warp + lane % 16])
            if lane == 0:
                partial[warp * (m // 16) + block] = high.bitcast(Float32)


class BalancedPair(DenseJoint):
    _standard = DenseJoint._transpose64

    @cute.jit
    def _transpose64(
        self, x, args, m, k, block, scratch, first: cutlass.Constexpr = True
    ):
        if cutlass.const_expr(first):
            self._standard(x, args, m, k, block, scratch, True)
        else:
            p = self.second
            scales, outer, inverse, q, s = args[:5]
            tid = cute.arch.thread_idx()[0]
            row0 = block // 40 * 64
            col0 = block % 40 * 32
            row = tid // 2
            col = tid % 2 * 16
            index = (row0 + row) * 1280 + col0 + col
            factor = (
                scales[p.scale_offset(index, 1280)].bitcast(Float8E4M3FN).to(Float32)
                * outer[0]
                * inverse[row0 + row]
            )
            words = nvvm.inline_ptx_hl(
                "ld.global.v2.u32 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[Uint32, Uint32],
                read_only_args=[x.iterator + index // 2],
            )
            mask = (row % 16) ^ ((row // 16) * 8)
            for j in cutlass.range_constexpr(8):
                a, b = p._decode_native_pair(Int32(words[j // 4] >> (8 * (j % 4))))
                scratch[row * 32 + ((col + 2 * j) ^ mask)] = a * factor
                scratch[row * 32 + ((col + 2 * j + 1) ^ mask)] = b * factor
            cute.arch.sync_threads()
            vals = cute.make_rmem_tensor(16, Float32)
            c = tid // 4
            r = tid % 4 * 16
            for j in cutlass.range_constexpr(16):
                vals[j] = scratch[(r + j) * 32 + (c ^ j ^ ((r // 16) * 8))]
            p.wide_rotate(vals, inverse, presigned=True)
            dest = (col0 + c) * m + row0 + r
            s[p.scale_offset(dest, m)] = p.wide_fit(
                vals, outer[0] * Float32(32), q, dest
            )


@torch.library.custom_op(
    "rtx_study::balance_dual", mutates_args=(), device_types="cuda"
)
def dual(dy: Tensor, sx: Tensor, sw: Tensor, sz: Tensor) -> list[Tensor]:
    eden._check_sm12x(dy.device)
    m, k = dy.shape
    eden._aligned(m, k)
    sign = ((128,), torch.float32)
    eden._check_buffers(
        dy.device,
        [dy, sx, sw, sz],
        [((m, 512), torch.bfloat16), sign, sign, ((m, 80), torch.float8_e4m3fn)],
    )
    if sz.data_ptr() % 4:
        raise ValueError("Unaligned Z scales")
    out = _fake_dual(dy, sx, sw, sz)
    partial = sx.new_empty(2 * (m // 16))
    base.launch(
        BalancedDual(partials=True),
        m,
        k,
        dy if dy.data_ptr() % 32 == 0 else dy.clone(),
        sx,
        sw,
        *out[:4],
        partial,
        out[4],
        sz,
        out[5],
    )
    return out


@dual.register_fake
def _fake_dual(dy, sx, sw, sz):
    return [*eden._dual_peaks_fake(dy, sx, sw), sx.new_empty(dy.shape[0])]


@torch.library.custom_op(
    "rtx_study::balance_pair", mutates_args=(), device_types="cuda"
)
def pair(first: list[Tensor], second: list[Tensor]) -> list[Tensor]:
    n = second[0].shape[0]
    if (
        first[0].shape != (512, 640)
        or second[0].shape != (n, 640)
        or any(
            x[0].dtype != torch.uint8 or x[0].data_ptr() % 8 for x in (first, second)
        )
    ):
        raise ValueError("Expected aligned D512 H1280 NVFP4 partners")
    eden._check_buffers(first[0].device, [second[3]], [((n,), torch.float32)])
    if first[0].device != second[0].device:
        raise ValueError("Expected same GPU")
    a, m, k, u, o = base._spec(first, False)
    b, n, h, v, t = base._spec([*second[:3], second[3][:128], *second[4:]], False)
    v = (*v[:3], second[3], *v[4:])
    base.launch(BalancedPair(a, b, m, k, n, h, 32, 128), m, k, *u, *v)
    return [*o, *t]


@pair.register_fake
def _fake_pair(first, second):
    return [*base._outputs(*first), *base._outputs(*second)]


class _Balanced(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan):
        return eden._SiTU.forward(ctx, x, g, w, 0.5, plan, False, None)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        plan = ctx.plan
        r, pre, *packed = ctx.saved_tensors
        a, b, w, z = packed[:3], packed[3:6], packed[6:9], packed[9:]
        dy = dy.contiguous()
        n, p = dy.numel() // 16, pre.numel() // 16
        coin, rw, rx, rgx, rgw = torch.rand(
            512 + 2 * (n + p), device=dy.device, dtype=torch.float32
        ).split((512, n, n, p, p))
        sw, sx, sgx, sgw = coin.view(4, 128).unbind()
        row, rt, col, ct, high, inv = dual(dy, sx, sw, z[1])
        dx_max, dw_max = high.split(1)
        down = pair(
            [*w, sx, rt, dx_max, rx.view_as(rt)], [*z, inv, ct, dw_max, rw.view_as(ct)]
        )
        mm = eden._backward_mm
        dd = mm(
            (col, ct),
            z,
            sw,
            "partner_z",
            rw,
            plan,
            plan.z_tile,
            plan.down_dw_tile,
            maximum=dw_max,
            prepared=down[4:],
        )[0]
        qx, tx, qw, tw = mm(
            (row, rt),
            w,
            sx,
            "partner_z",
            rx,
            plan,
            plan.down_tile,
            "adjoint_paired_wide",
            r,
            pre,
            sgx,
            sgw,
            maximum=dx_max,
            prepared=down[:4],
        )
        mx, mw = eden._gradient_peaks(tx, tw).split(1)
        gu = eden._join_pair(
            [*b, sgx, tx, mx, rgx.view_as(tx)],
            [*a, sgw, tw, mw, rgw.view_as(tw)],
            1,
            "gate_up",
            plan.gu_tile,
            plan.x_tile,
            joint_tile=plan.joint_tile,
        )
        dx = mm(
            (qx, tx),
            b,
            sgx,
            "partner_z_gu",
            rgx,
            plan,
            plan.gu_tile,
            "row_restore",
            r,
            maximum=mx,
            prepared=gu[:4],
        )[0]
        dg = mm(
            (qw, tw),
            a,
            sgw,
            "partner_z",
            rgw,
            plan,
            plan.x_tile,
            plan.gu_dw_tile,
            maximum=mw,
            prepared=gu[4:],
        )[0]
        return dx, dg, dd, None


def situ(x, g, w, schedule, mode):
    if mode == "nn" or not torch.is_grad_enabled():
        return eden.situ_eden(x, g, w, schedule=schedule, rotation_size=16)
    flat, plan = eden._arguments(x, g, w, 0.5, 16, False, schedule)
    assert (
        mode == "balanced" and x.requires_grad and g.requires_grad and w.requires_grad
    )
    assert (
        plan.gate_path == "tma"
        and plan.adjoint_path == "paired_wide"
        and plan.row_restore
    )
    assert (
        plan.joint_tile == "64x32x128"
        and plan.joint_peaks
        and plan.joint_dy
        and plan.batch_draws
        and plan.joint_round
    )
    assert flat.shape[1] == 512 and w.shape == (512, 1280)
    plan = eden._DenseRotationPlan(
        **{key: getattr(plan, key) for key in eden._DENSE_FIELDS}
    )
    return _Balanced.apply(flat, g, w, plan).view_as(x)
