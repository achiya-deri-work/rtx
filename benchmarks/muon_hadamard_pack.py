"""One-pass shared-basis RHT and fixed-outer MS-EDEN or 4/6 for D512 forward."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int16, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import _aligned, _check_buffers
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_direct import SaveBoth
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.nvfp4_rng import philox_uniform

from .direct_scale_probe import Probe, _gemm, _pack_pair_fake


@dataclass(frozen=True)
class ForwardPair(SaveBoth):
    rotation_size: int = 128
    fit: str = "eden"
    vpl = 16
    ptx_pairs = False

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args, m).launch(
            grid=((m + n) // 4, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.jit
    def row(self, src, q, s, signs, key, idx, outer, stream: cutlass.Constexpr):
        start = idx * 16
        t = cute.make_rmem_tensor(16, Float32)
        raw = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[src.iterator + start],
        )
        for j in cutlass.range_constexpr(8):
            t[2 * j] = Uint16(raw[j]).bitcast(BFloat16).to(Float32)
            t[2 * j + 1] = Uint16(raw[j] >> 16).bitcast(BFloat16).to(Float32)
        if cutlass.const_expr(self.rotation_size > 0):
            mask = signs[idx % 32]
            for j in cutlass.range_constexpr(16):
                t[j] = (t[j].bitcast(Int32) ^ (((mask >> j) & 1) << 31)).bitcast(
                    Float32
                )
            self.wide_rotate(t, signs, True)
        if cutlass.const_expr(self.fit == "46"):
            self.encode(t, q, s, start, 512, outer)
        else:
            # One 16-value block per lane. The common encoder stores one
            # provisional BF16 scale. Map that store to a register and
            # directly consume its returned bits, with no global scratch.
            tmp = cute.make_rmem_tensor(cute.make_layout(1, stride=0), BFloat16)
            bits = self.wide_eden(t, signs, q, tmp, start, rotate=False)
            val = cute.arch.fmin(bits.bitcast(Float32) / outer, Float32(448))
            if cutlass.const_expr(self.fit == "sr"):
                coin = philox_uniform(key, idx, stream)
                exp = cutlass.max(val.bitcast(Int32) >> 23, Int32(121))
                steps = val * ((Int32(257) - exp) << 23).bitcast(Float32)
                whole = Int32(steps)
                code = (exp - 121) * 8 + whole
                if coin < steps - whole.to(Float32):
                    code += 1
            else:
                packed = nvvm.inline_ptx_hl(
                    "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r0};",
                    write_only_types=[Int16],
                    read_only_args=[val],
                )
                code = Int32(packed) & 255
            s[self.scale_offset(start, 512)] = Uint8(code)

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        w, signs, key, f, qx, sx, qw, sw = args
        idx = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if idx == 0:
            f[0], f[1] = fx, fw
        if idx < m * 32:
            self.row(x, qx, sx, signs, key, idx, fx, 0)
        else:
            self.row(w, qw, sw, signs, key, idx - m * 32, fw, 1)


@torch.library.custom_op(
    "rtx_probe::hadamard_fit_pair", mutates_args=(), device_types="cuda"
)
def pack(
    x: torch.Tensor,
    w: torch.Tensor,
    signs: torch.Tensor,
    key: torch.Tensor,
    size: int,
    fit: str,
) -> list[torch.Tensor]:
    _check_sm12x(x.device)
    m, k = x.shape
    n = w.shape[0]
    if (
        size not in (0, 16, 128)
        or fit not in ("46", "eden", "sr")
        or k != 512
        or n not in (512, 1536)
    ):
        raise ValueError("Expected D512 and supported rotation and scale fit")
    _aligned(m, n, k)
    _check_buffers(
        x.device,
        [x, w, signs, key],
        [
            ((m, k), torch.bfloat16),
            ((n, k), torch.bfloat16),
            ((32,), torch.int32),
            ((2,), torch.int64),
        ],
    )
    x, w = (a if a.data_ptr() % 32 == 0 else a.clone() for a in (x, w))
    out = fake(x, w, signs, key, size, fit)
    launch(ForwardPair(size, fit), m, n, x, w, signs, key, out[-1], *out[:4])
    return out


@pack.register_fake
def fake(x, w, signs, key, size, fit):
    return _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)


class Hadamard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, signs, key, size, fit):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        qx, sx, qw, sw, f = pack(x, w, signs, key, size, fit)
        return _gemm(
            qx, qw, sx, sw, f, "projection_wide" if w.shape[0] == 1536 else "plain"
        )

    @staticmethod
    def backward(ctx, dy):
        dx, dw, *_ = Probe.backward(ctx, dy)
        return dx, dw, None, None, None, None


def projection(x, w, signs, key, size, fit):
    if x.shape[-1] != 512:
        raise ValueError("Expected D512")
    return Hadamard.apply(x.view(-1, 512), w, signs, key, size, fit).view(
        *x.shape[:-1], w.shape[0]
    )
