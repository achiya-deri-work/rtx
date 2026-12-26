"""Study-only D512/D768/D1024 RMSNorm with a native QKV operand and BF16 dW source."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx import fp8
from rtx.experimental_direct_projection import _Direct, _gemm
from rtx.experimental_situ_eden import _alloc, _check_buffers
from rtx.fp4 import _check_sm12x
from rtx.fp8_bwd import _intern_bwd_config, _mxfp8_bwd_compiler_visible
from rtx.kernels.eden_projection import PairPack
from rtx.kernels.mx_attention_cute import _encode, _sum
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.nvfp4_gate_epilogue import _store8
from rtx.kernels.nvfp4_swiglu import _load8

from .tail_fast_layers import shared_schedules


@dataclass(frozen=True)
class Producer(PairPack):
    """One warp per row. NV weight tiles share the grid with the row warps."""

    mode: str
    dense: bool = True

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        blocks = m // 4
        if cutlass.const_expr(self.mode == "nv"):
            blocks += n * (self.width // 128) // 8
        self.produce(x, args, m).launch(
            grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.jit
    def mx(self, v, q, s, base, lane):
        # The two halves of the warp hold opposite halves of each 16.
        peak = Int32(0)
        for j in cutlass.range_constexpr(8):
            peak = cutlass.max(peak, v[j].bitcast(Int32) & 0x7FFFFFFF)
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 16))
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
        code = cutlass.max((peak >> 23) - 8 + Int32((peak & 0x7FFFFF) > 0x600000), 0)
        factor = ((Int32(254) - cutlass.max(code, 1)) << 23).bitcast(Float32)
        if peak > 0x7F800000:
            code = Int32(255)
            factor = Float32(0)
        if (lane < 16) & (lane % 2 == 0):
            row = base // self.width
            tile = row // 128 * (self.width // 128) + (base % self.width) // 128
            s[tile * 512 + row % 32 * 16 + row // 32 % 4 * 4 + base // 32 % 4] = Uint8(
                code
            )
        words = cute.make_rmem_tensor(2, Uint32)
        for j in cutlass.range_constexpr(0, 8, 4):
            a = _encode(v[j] * factor, v[j + 1] * factor)
            b = _encode(v[j + 2] * factor, v[j + 3] * factor)
            words[j // 4] = Uint32(a) | (Uint32(b) << 16)
        nvvm.inline_ptx_hl(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + base, words[0], words[1]],
        )

    @cute.jit
    def load(self, t, pos):
        words = _load8(t, pos)
        vals = cute.make_rmem_tensor(8, Float32)
        for i in cutlass.range_constexpr(4):
            vals[2 * i] = Float32(Uint16(words[i]).bitcast(BFloat16))
            vals[2 * i + 1] = Float32(Uint16(words[i] >> 16).bitcast(BFloat16))
        return vals

    @cute.kernel
    def produce(self, x, args, m: Int32):
        g, w, z, inv, q, s, qw, sw, f = args
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        if row < m:
            col = lane % 16 * 16 + lane // 16 * 8
            chunks = cutlass.const_expr(self.width // 256)
            data = cute.make_rmem_tensor((chunks, 8), Float32)
            ss = Float32(0)
            for i in cutlass.range_constexpr(chunks):
                part = self.load(x, row * self.width + col + i * 256)
                for j in cutlass.range_constexpr(8):
                    data[i, j] = part[j]
                    ss += part[j] * part[j]
            r = cute.math.rsqrt(
                _sum(ss, 32) * (1.0 / self.width) + Float32(1e-6), fastmath=True
            )
            if lane == 0:
                inv[row] = r
            for i in cutlass.range_constexpr(chunks):
                base = row * self.width + col + i * 256
                v = cute.make_rmem_tensor(8, Float32)
                gain = self.load(g, col + i * 256)
                words = cute.make_rmem_tensor(4, Uint32)
                for j in cutlass.range_constexpr(4):
                    a = data[i, 2 * j] * r * gain[2 * j]
                    b = data[i, 2 * j + 1] * r * gain[2 * j + 1]
                    word = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Uint32],
                        read_only_args=[b, a],
                    )
                    words[j] = word
                    v[2 * j] = Float32(Uint16(word).bitcast(BFloat16))
                    v[2 * j + 1] = Float32(Uint16(word >> 16).bitcast(BFloat16))
                if cutlass.const_expr(self.dense):
                    _store8(z.iterator + base, words)
                if cutlass.const_expr(self.mode == "nv"):
                    word, scale = self.encode46(v, Float32(1 / 128), False)
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[q.iterator + base // 2, word],
                    )
                    if lane < 16:
                        s[self.scale_offset(base, self.width)] = scale
                elif cutlass.const_expr(self.mode == "mx"):
                    self.mx(v, q, s, base, lane)
        else:
            if cutlass.const_expr(self.mode == "nv"):
                if (row == m) & (lane == 0):
                    f[0], f[1] = Float32(1 / 128), Float32(1 / 1024)
                self.pack(w, qw, sw, row - m, Float32(1 / 1024))


def _buffers(x, g, w, mode, dense=True):
    m, k = x.shape
    if (
        k not in (512, 768, 1024)
        or m <= 0
        or m % 128
        or m * k * 3 >= 2**31
        or mode not in ("mx", "nv", "base")
    ):
        raise ValueError("Expected aligned D512, D768 or D1024 QKV")
    _check_buffers(
        x.device,
        [x, g, w],
        [
            ((m, k), torch.bfloat16),
            ((k,), torch.bfloat16),
            ((3 * k, k), torch.bfloat16),
        ],
    )
    out = [
        torch.empty_like(x) if dense else x.new_empty(0),
        x.new_empty(m, dtype=torch.float32),
    ]
    if mode == "nv":
        return [
            *out,
            *_alloc(x, m, k),
            *_alloc(w, 3 * k, k),
            x.new_empty(2, dtype=torch.float32),
        ]
    if mode == "mx":
        out += [
            x.new_empty((m, k), dtype=torch.float8_e4m3fn),
            fp8._allocate_scales(m, k, "mma128", x.device),
        ]
    return out + [x.new_empty(0) for _ in range(7 - len(out))]


@torch.library.custom_op(
    "rtx_experimental::study_qkv_norm", mutates_args=(), device_types="cuda"
)
def _produce(
    x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, mode: str, dense: bool = True
) -> list[torch.Tensor]:
    _check_sm12x(x.device)
    out = _buffers(x, g, w, mode, dense)
    if any(t.data_ptr() % 16 for t in (x, g, w)):
        raise ValueError("Expected aligned inputs")
    launch(
        Producer(x.shape[1], True, mode, dense), x.shape[0], w.shape[0], x, g, w, *out
    )
    return out


_produce.register_fake(_buffers)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, mode):
        z, inv, *packed = _produce(x, g, w, mode)
        ctx.save_for_backward(x, g, inv)
        ctx.mark_non_differentiable(*packed)
        ctx.set_materialize_grads(False)
        return z, *packed

    @staticmethod
    def backward(ctx, dy, *unused):
        x, g, inv = ctx.saved_tensors
        return *norm_grad(dy, x, g, inv), None, None


def norm_grad(dy, x, g, inv):
    hat = x.float() * inv[:, None]
    v = dy.float() * g.float()
    dx = (v - hat * (hat * v).mean(1, keepdim=True)) * inv[:, None]
    dg = (hat * dy.float()).sum(0)
    return dx.bfloat16(), dg.bfloat16()


@torch.library.custom_op(
    "rtx_experimental::study_qkv_mx", mutates_args=(), device_types="cuda"
)
def _mx(q: torch.Tensor, s: torch.Tensor, w: torch.Tensor, idx: int) -> torch.Tensor:
    _check_sm12x(w.device)
    m, k = q.shape
    n = 3 * k
    if k not in (512, 768, 1024) or m <= 0 or m % 128 or m * n >= 2**31 or idx != 1:
        raise ValueError("Expected the frozen MX QKV schedule")
    _check_buffers(
        w.device,
        [q, s, w],
        [
            ((m, k), torch.float8_e4m3fn),
            ((m // 128, k // 128, 512), torch.float8_e8m0fnu),
            ((n, k), torch.bfloat16),
        ],
    )
    if any(t.data_ptr() % 16 for t in (q, s, w)):
        raise ValueError("Expected aligned inputs")
    cfg, _ = shared_schedules(idx, m, n, k)
    with torch.cuda.device(w.device):
        wc = cfg.resolved_weight_quant()
        qw = w.new_empty(w.shape, dtype=torch.float8_e4m3fn)
        sw = fp8._allocate_scales(n, k, wc.scale_layout, w.device)
        fp8.compile_mxfp8_quant(n, k, wc)(w, qw, sw)
        out = _mx_fake(q, s, w, idx)
        fp8.compile_mxfp8_gemm(fp8.MXFP8Problem(m, n, k), cfg.gemm)(q, qw, s, sw, out)
        return out


@_mx.register_fake
def _mx_fake(q, s, w, idx):
    return w.new_empty((q.shape[0], w.shape[0]))


class _Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, w, q, s, qw, sw, f, spec, key):
        ctx.save_for_backward(z, w)
        ctx.key = key
        if key:
            return _mx(q, s, w, spec)
        tile, ctx.dx, ctx.dw, ctx.parallel = spec
        ctx.prepack = False
        return _gemm(q, qw, s, sw, f, tile)

    @staticmethod
    def backward(ctx, dy):
        if ctx.key:
            dx, dw = _mxfp8_bwd_compiler_visible(
                dy.contiguous(), *ctx.saved_tensors, ctx.key
            )
        else:
            dx, dw, *_ = _Direct.backward(ctx, dy)
        return dx, dw, None, None, None, None, None, None, None


def config(mode, spec, m, k):
    if mode == "mx":
        if spec != 1:
            raise ValueError("Expected MX plan 1")
        return _intern_bwd_config(shared_schedules(spec, m, k * 3, k)[1])
    if mode != "nv":
        raise ValueError("Expected NV or MX")
    return ""


def fused(x, g, w, spec, key):
    z, *packed = _Norm.apply(x.view(-1, x.shape[-1]), g, w, "mx" if key else "nv")
    return _Packed.apply(z, w, *packed, spec, key).view(*x.shape[:-1], w.shape[0])
