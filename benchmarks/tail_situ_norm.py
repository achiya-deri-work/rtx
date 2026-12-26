"""SiTU with a fused prenorm producer for the two fullgraph training cases."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx import experimental_mxfp8_glu as mx
from rtx import experimental_situ_eden as nv
from rtx.kernels.mx_attention_cute import _encode, _sum
from rtx.kernels.mxfp8_saved import launch, load_bf4, scale_for
from rtx.kernels.mxfp8_saved_dw import exchange, put, transpose_tile
from rtx.kernels.situ_eden_peaks import Peaks, _warp_max

from .tail_prenorm import Producer, norm_grad


@dataclass(frozen=True)
class NormPeaks(Peaks):
    """Preserve current outer scale and detached square-root row equalization."""

    @property
    def compact(self):
        return True

    @cute.jit
    def __call__(self, x, args, m: Int32, width: Int32, stream):
        gain, inv, gu, down, r, ones, partial, factors = args
        self.rows((x, gain, inv), gu, down, r, ones, partial, m).launch(
            grid=((m + self.weight_chunks) // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(partial, factors, m, ones).launch(
            grid=(3, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.jit
    def input_row(self, src, row, lane, r, partial):
        x, gain, inv = src
        col = lane % 16 * 16 + lane // 16 * 8
        chunks = cutlass.const_expr(self.k // 256)
        data = cute.make_rmem_tensor((chunks, 8), Float32)
        ss = Float32(0)
        for i in cutlass.range_constexpr(chunks):
            part = Producer.load(self, x, row * self.k + col + i * 256)
            for j in cutlass.range_constexpr(8):
                data[i, j] = part[j]
                ss += part[j] * part[j]
        scale = cute.math.rsqrt(
            _sum(ss, 32) * (1.0 / self.k) + Float32(1e-6), fastmath=True
        )
        bits = Int32(0)
        for i in cutlass.range_constexpr(chunks):
            g = Producer.load(self, gain, col + i * 256)
            for j in cutlass.range_constexpr(8):
                v = Float32(BFloat16((data[i, j] * scale) * g[j]))
                bits = cutlass.max(bits, v.bitcast(Int32) & 0x7FFFFFFF)
        peak = _warp_max(bits).bitcast(Float32)
        if lane == 0:
            inv[row] = scale
            partial[row] = self.equalize(peak, row, r)


@dataclass(frozen=True)
class RestorePack(Producer):
    """Recreate the BF16 value after current peaks are known, directly in 4/6."""

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.restore(x, *args).launch(
            grid=(m * self.width // 1024, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def restore(self, x, gain, inv, r, f, q, s):
        warp = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        k = self.width
        tile = warp // 64
        row = tile // (k // 128) * 128 + warp // 2 % 32 + lane % 16 // 4 * 32
        col = tile % (k // 128) * 128 + warp % 2 * 64 + lane % 4 * 16 + lane // 16 * 8
        at = row * k + col
        part = self.load(x, at)
        g = self.load(gain, col)
        v = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(8):
            v[j] = Float32(BFloat16((part[j] * inv[row]) * g[j])) / r[row]
        word, scale = self.encode46(v, f[0], False)
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};", read_only_args=[q.iterator + at // 2, word]
        )
        if lane < 16:
            s[tile * 1024 + warp % 2 * 512 + warp // 2 % 32 * 16 + lane] = scale


def _check(x, g, gu, down):
    m, k, h, o = mx._check_launch(x, gu, down)
    if (k, h) not in ((512, 1280), (1024, 2560)) or o != k:
        raise ValueError("Expected the D512 or D1024 decoder")
    mx._validate_buffers(x, [g], [((k,), torch.bfloat16)])
    return m, k, h, o


@torch.library.custom_op(
    "rtx_experimental::study_situ_peaks", mutates_args=(), device_types="cuda"
)
def _nv_input(
    x: torch.Tensor,
    g: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    compiled: bool,
) -> list[torch.Tensor]:
    m, k, h, o = _check(x, g, gu, down)
    op = NormPeaks(k, h, o, 0.5, compiled, True)
    inv, r, ones, factors, q, s = _nv_fake(x, g, gu, down, compiled)
    partial = r.new_empty(m + op.weight_chunks)
    launch(op, m, k, x, g, inv, gu, down, r, ones, partial, factors)
    launch(RestorePack(k, False, "nv", False), m, k, x, g, inv, r, factors, q, s)
    return [inv, r, ones, factors, q, s]


@_nv_input.register_fake
def _nv_fake(x, g, gu, down, compiled):
    return [
        x.new_empty(x.shape[0], dtype=torch.float32),
        *nv._peaks_fake(x, gu, down, 0.5, compiled),
        *nv._alloc(x, *x.shape),
    ]


class NVSiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, g, plan):
        if not (
            plan.gate_path == "tma"
            and plan.linear_pack
            and plan.joint_peaks
            and plan.rotation_size == 16
        ):
            raise ValueError("Expected joint TMA plan")
        inv, r, ones, factors, qx, sx = _nv_input(
            x, g, gu, down, torch.compiler.is_compiling()
        )
        fx, fg, fz, fd = factors.split(1)
        rg, rd = ones.split((gu.shape[0], down.shape[0]))
        a = (qx, sx, fx)
        b = (*nv._prepare(gu, [fg, rg], "linear_gu_row"), fg)
        w = (*nv._prepare(down, [fd, rd], "linear_down_row"), fd)
        pre, q, s = nv._mm(
            a, b, plan.gate_warps, "gate_tma_row", r, factors=factors[:2]
        )
        z = (q, s, fz)
        out = nv._mm(z, w, plan.gate_warps, k128=plan.down_k128, factors=factors[2:])[0]
        ctx.plan = plan
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.experts = 1
        ctx.dx_panel = 0
        ctx.joint_peaks = True
        # Keep the dense SiTU adjoint's original 14 tensors in order.
        ctx.save_for_backward(r, pre, *a, *b, *w, *z, x, g, inv)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, g, inv = ctx.saved_tensors[-3:]
        dz, dgu, dd, *_ = nv._SiTU.backward(ctx, dy)
        dx, dg = norm_grad(dz, x, g, inv)
        return dx, dgu, dd, dg, None


@dataclass(frozen=True)
class MXNorm(Producer):
    """SiTU uses row-major codes instead of the QKV MMA128 scale permutation."""

    @cute.jit
    def mx(self, v, q, s, base, lane):
        peak = Int32(0)
        for j in cutlass.range_constexpr(8):
            peak = cutlass.max(peak, v[j].bitcast(Int32) & 0x7FFFFFFF)
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 16))
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
        factor, code = scale_for(peak, 0)
        if (lane < 16) & (lane % 2 == 0):
            s[base // 32] = code
        words = cute.make_rmem_tensor(2, Uint32)
        for j in cutlass.range_constexpr(0, 8, 4):
            a = _encode(v[j] * factor, v[j + 1] * factor)
            b = _encode(v[j + 2] * factor, v[j + 3] * factor)
            words[j // 4] = Uint32(a) | (Uint32(b) << 16)
        nvvm.inline_ptx_hl(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + base, words[0], words[1]],
        )


@dataclass(frozen=True)
class MXGateAxes:
    m: int
    n: int
    k: int

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.columns(x, *args).launch(
            grid=((self.m + self.n) * self.k // 4096, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def tile(
        self,
        x,
        g,
        inv,
        q,
        s,
        buf,
        block,
        rows: cutlass.Constexpr,
        normalize: cutlass.Constexpr,
    ):
        lane = cute.arch.lane_idx()
        r = cute.arch.warp_idx() * 4 + lane // 8
        c = lane % 8 * 4
        group = block // (self.k // 32) * 4
        feature = block % (self.k // 32) * 32
        if cutlass.const_expr(normalize):
            gain = load_bf4(g, feature + c)
        for i in cutlass.range_constexpr(4):
            row = (group + i) * 32 + r
            part = load_bf4(x, row * self.k + feature + c)
            t = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(4):
                t[j] = part[j]
                if cutlass.const_expr(normalize):
                    t[j] = Float32(BFloat16((part[j] * inv[row]) * gain[j]))
            put(buf, r, c, t, i)
        cute.arch.sync_threads()
        transpose_tile(buf, q, s, Int32(0), feature, group, rows, False, 4)

    @cute.kernel
    def columns(self, x, g, inv, gu, xt, wt, sxt, swt):
        block = cute.arch.block_idx()[0]
        split = cutlass.const_expr(self.m * self.k // 4096)
        buf = exchange(4)
        if block < split:
            self.tile(x, g, inv, xt, sxt, buf, block, self.m, True)
        else:
            self.tile(gu, g, inv, wt, swt, buf, block - split, self.n, False)


def _mx_input(x, g):
    m, k = x.shape
    q = x.new_empty(x.shape, dtype=torch.uint8)
    s = x.new_empty((m, k // 32), dtype=torch.uint8)
    inv = x.new_empty(m, dtype=torch.float32)
    dummy = x.new_empty(0)
    launch(
        MXNorm(k, False, "mx", False),
        m,
        k,
        x,
        g,
        dummy,
        dummy,
        inv,
        q,
        s,
        dummy,
        dummy,
        dummy,
    )
    return inv, q, s


@torch.library.custom_op(
    "rtx_experimental::study_situ_mx_norm", mutates_args=(), device_types="cuda"
)
def _mx_fwd(
    x: torch.Tensor, g: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, tile: str
) -> list[torch.Tensor]:
    m, k, h, o = _check(x, g, gu, down)
    key = mx._key(m, k, h, o, tile)
    cfg = mx._parse(key)
    inv, q, codes = _mx_input(x, g)
    z, s, a, b = mx._mlp_forward._allocate(x, gu, down, cfg, packed=True)
    pre = x.new_empty((m, h * 2))
    out = torch.empty_like(x)
    mx._mlp_forward._launch(
        q, gu, down, [out, z, s, *a, *b], "situ", key, codes, preactivation=pre
    )
    return [out, inv, z, s, pre]


@_mx_fwd.register_fake
def _mx_fwd_fake(x, g, gu, down, tile):
    m = x.size(0)
    h = down.size(1)
    return [
        torch.empty_like(x),
        x.new_empty(m, dtype=torch.float32),
        x.new_empty((m, h), dtype=torch.float8_e4m3fn),
        x.new_empty((m, h // 32), dtype=torch.uint8),
        x.new_empty((m, h * 2)),
    ]


@torch.library.custom_op(
    "rtx_experimental::study_situ_mx_grad", mutates_args=(), device_types="cuda"
)
def _mx_bwd(
    x: torch.Tensor,
    g: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    dy: torch.Tensor,
    inv: torch.Tensor,
    z: torch.Tensor,
    s: torch.Tensor,
    pre: torch.Tensor,
) -> list[torch.Tensor]:
    from rtx.fp8_bwd import _bwd_runner_for_shape
    from rtx.kernels.mxfp8 import MXFP8Problem
    from rtx.kernels.mxfp8_moe_saved import compile_derivative
    from rtx.kernels.mxfp8_saved_dw import reblock

    m, k, h, o = _check(x, g, gu, down)
    mx._validate_buffers(
        x,
        [dy, inv, z, s, pre],
        [
            ((m, o), x.dtype),
            ((m,), torch.float32),
            ((m, h), torch.float8_e4m3fn),
            ((m, h // 32), torch.uint8),
            ((m, h * 2), x.dtype),
        ],
    )
    _, gk, dk = mx._backward_keys(mx._key(m, k, h, o), m, k, h, o)
    with torch.cuda.device(x.device):
        d = _bwd_runner_for_shape(MXFP8Problem(m, o, h), dk, x.device)
        gate = _bwd_runner_for_shape(MXFP8Problem(m, h * 2, k), gk, x.device)
        dx, dgu, dd = _mx_bwd_fake(x, g, gu, down, dy, inv, z, s, pre)
        d.dx.quantize(dy, down)
        reblock(dy, z.view(torch.uint8), s, d.dw)
        d.dw.matmul(dd)
        dh = x.new_empty((m, h))
        d.dx.matmul(dh)
        compile_derivative(1, m, h, False, situ=True, prepared_product=True)(
            dh,
            pre,
            s.new_empty(0),
            z.view(torch.uint8),
            s,
            *mx._operands(gate),
            d.dw.quantized_b.view(torch.uint8),
            d.dw.scales_b.view(torch.uint8),
        )
        launch(
            MXGateAxes(m, h * 2, k),
            m,
            h * 2,
            x,
            g,
            inv,
            gu,
            gate.dw.quantized_b,
            gate.dx.quantized_b,
            gate.dw.scales_b,
            gate.dx.scales_b,
        )
        caller = torch.cuda.current_stream(x.device)
        gate.dw_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(gate.dw_stream):
                gate.dw.matmul(dgu)
            gate.dx.matmul(dx)
        finally:
            caller.wait_stream(gate.dw_stream)
        return [dx, dgu, dd]


@_mx_bwd.register_fake
def _mx_bwd_fake(x, g, gu, down, dy, inv, z, s, pre):
    return [torch.empty_like(t) for t in (x, gu, down)]


class MXSiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, g, tile):
        y, inv, z, s, pre = _mx_fwd(x, g, gu, down, tile)
        ctx.save_for_backward(x, g, gu, down, inv, z, s, pre)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, g, gu, down, inv, z, s, pre = ctx.saved_tensors
        dz, dgu, dd = _mx_bwd(x, g, gu, down, dy.contiguous(), inv, z, s, pre)
        dx, dg = norm_grad(dz, x, g, inv)
        return dx, dgu, dd, dg, None


def project(x, g, gu, down, plan):
    impl = MXSiTU if isinstance(plan, str) else NVSiTU
    return impl.apply(x.view(-1, x.shape[-1]), gu, down, g, plan).view_as(x)
