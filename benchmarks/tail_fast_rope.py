"""D64 interleaved RoPE experiment on packed decoder QKV, including the adjoint."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, cute
from torch import Tensor

from rtx.kernels.mx_attention_cute import _sum
from rtx.kernels.mxfp8_saved import launch, load_bf4, store_bf4


@dataclass(frozen=True)
class Rotary:
    heads: int
    seq: int
    rows: int
    backward: bool
    # A forward panel can write into the final, full-batch Q and K planes.
    plane_stride: int = 0

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.kernel(x, *args, m).launch(
            grid=(m // (4 * self.rows), 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, weight, cos, sin, q, k, v, out, partial, m):
        # Warp w owns row w + i * total_warps. Lanes 0..15 own Q, 16..31 K.
        # Four adjacent channels per lane. RoPE pairs are local. No shared scratch.
        lane = cute.arch.lane_idx()
        warp = 4 * cute.arch.block_idx()[0] + cute.arch.warp_idx()
        part = lane // 16
        col = (lane % 16) * 4
        dim = self.heads * 64
        w = load_bf4(weight, lane * 4)
        accum = cute.make_rmem_tensor((4,), Float32)
        accum.fill(0.0)
        for i in cutlass.range(0, self.rows, unroll=1):
            row = warp + i * (m // self.rows)
            tok = row // self.heads
            offset = tok * (3 * dim) + part * dim + (row % self.heads) * 64 + col
            base = row * 64 + col
            angle = (tok % self.seq) * 32 + col // 2
            a = load_bf4(x, offset)
            ss = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                ss += a[j] * a[j]
            inv = cute.math.rsqrt(_sum(ss, 16) * (1.0 / 64.0) + 1e-6, fastmath=True)
            u = cute.make_rmem_tensor((4,), Float32)
            vec = cute.make_rmem_tensor((4,), Float32)
            y = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                u[j] = a[j] * inv
            if cutlass.const_expr(self.backward):
                if part == 0:
                    grad = load_bf4(q, base)
                    bypass = load_bf4(v, base)
                    store_bf4(out, offset + 2 * dim, bypass)
                    for j in cutlass.range_constexpr(4):
                        vec[j] = grad[j]
                else:
                    grad = load_bf4(k, base)
                    for j in cutlass.range_constexpr(4):
                        vec[j] = grad[j]
            else:
                for j in cutlass.range_constexpr(4):
                    vec[j] = Float32(BFloat16(u[j] * w[j]))
            for j in cutlass.range_constexpr(2):
                c = cos[angle + j]
                s = sin[angle + j]
                if cutlass.const_expr(self.backward):
                    s = -s
                y[j * 2] = vec[2 * j] * c - vec[2 * j + 1] * s
                y[j * 2 + 1] = vec[2 * j] * s + vec[2 * j + 1] * c
            if cutlass.const_expr(self.backward):
                dot = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    g = Float32(BFloat16(y[j]))
                    accum[j] += g * u[j]
                    vec[j] = g * w[j]
                    dot += u[j] * vec[j]
                avg = _sum(dot, 16) * (1.0 / 64.0)
                for j in cutlass.range_constexpr(4):
                    y[j] = inv * (vec[j] - u[j] * avg)
                store_bf4(out, offset, y)
            else:
                if cutlass.const_expr(self.plane_stride > 0):
                    store_bf4(out, part * self.plane_stride + base, y)
                else:
                    store_bf4(out, part * m * 64 + base, y)
        if cutlass.const_expr(self.backward):
            for j in cutlass.range_constexpr(4):
                partial[warp * 128 + lane * 4 + j] = accum[j]


def check(x, w, c, s, rows):
    b, t, n = x.shape
    if (
        n % 192
        or n <= 0
        or t <= 0
        or b <= 0
        or x.numel() >= 2**31
        or rows not in (1, 2, 4, 8, 16)
        or (x.numel() // 192) % (4 * rows)
        or w.shape != (2, 64)
        or s.shape != (t, 32)
        or c.shape != s.shape
    ):
        raise ValueError(
            "Expected complete D64 decoder rows and compact interleaved tables"
        )
    for a, dtype in zip(
        (x, w, c, s),
        (torch.bfloat16, torch.bfloat16, torch.float32, torch.float32),
        strict=True,
    ):
        if (
            a.device != x.device
            or a.dtype != dtype
            or not a.is_contiguous()
            or a.data_ptr() % 8
        ):
            raise ValueError("Unaligned or incompatible decoder input")
    return b, t, n // 192


@torch.library.custom_op(
    "rtx_experimental::study_rotary64", mutates_args=(), device_types="cuda"
)
def forward(x: Tensor, w: Tensor, c: Tensor, s: Tensor) -> Tensor:
    b, t, h = check(x, w, c, s, 1)
    y = fake_f(x, w, c, s)
    empty = x.new_empty(4)
    launch(Rotary(h, t, 1, False), b * t * h, 64, x, w, c, s, empty, empty, empty, y, c)
    return y


@forward.register_fake
def fake_f(x, w, c, s):
    return x.new_empty((2, *x.shape[:2], x.shape[-1] // 192, 64))


@torch.library.custom_op(
    "rtx_experimental::study_rotary64_grad", mutates_args=(), device_types="cuda"
)
def backward(
    x: Tensor,
    w: Tensor,
    c: Tensor,
    s: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    rows: int,
) -> tuple[Tensor, Tensor]:
    b, t, h = check(x, w, c, s, rows)
    if any(
        g.shape != (b, t, h, 64)
        or g.device != x.device
        or g.dtype != x.dtype
        or not g.is_contiguous()
        or g.data_ptr() % 8
        for g in (q, k, v)
    ):
        raise ValueError("Expected three contiguous BF16 gradients")
    out, partial = fake_b(x, w, c, s, q, k, v, rows)
    launch(Rotary(h, t, rows, True), b * t * h, 64, x, w, c, s, q, k, v, out, partial)
    return out, partial


@backward.register_fake
def fake_b(x, w, c, s, q, k, v, rows):
    return torch.empty_like(x), c.new_empty((x.numel() // 192 // rows, 2, 64))


class Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, c, s, rows):
        ctx.save_for_backward(x, w, c, s)
        ctx.rows = rows
        q, k = forward(x, w, c, s).unbind(0)
        return q, k, x.view(x.shape[0], x.shape[1], 3, -1, 64)[:, :, 2]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, q, k, v):
        x, w, c, s = ctx.saved_tensors
        dx, partial = backward(
            x, w, c, s, q.contiguous(), k.contiguous(), v.contiguous(), ctx.rows
        )
        return dx, partial.sum(0).to(w.dtype), None, None, None


def core(qkv, qw, kw, c, s, eps, *, rows=8, causal=True):
    if eps != 1e-6 or c.requires_grad or s.requires_grad:
        raise ValueError("Expected 1e-6 epsilon and fixed rotary tables")
    q, k, v = Pair.apply(qkv, torch.stack((qw, kw)), c, s, rows)
    y = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal
    )
    return y.transpose(1, 2).reshape(*qkv.shape[:2], -1)
