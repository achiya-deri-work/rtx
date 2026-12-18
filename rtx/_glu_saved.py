"""Gated products with a selectable saved representation for the down weight VJP."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton
from triton.language.extra.cuda import libdevice

from .kernels.qk_prologue import _mxfp8_scale


@triton.jit
def _load_plane(P, S, row, i, H):
    groups = tl.cdiv(H, 32)
    data = tl.load(P + row * groups * 32 + i, i < H, 0.).to(tl.float32)
    code = tl.load(S + row * groups + i // 32, i < H, 127).to(tl.int32)
    scale = tl.where(code == 0, 5.877471754111438e-39, (code << 23).to(tl.float32, bitcast=True))
    # Preserve the original BF16 decode boundary even inside fused derivatives.
    return (data * scale).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gate(GU, Y, P, S, DY, DGU, H, ACT: tl.constexpr, MX_FORWARD: tl.constexpr,
          TILE: tl.constexpr, CODES):
    row = tl.program_id(0)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = row.to(tl.int64) * H + i
    index = row.to(tl.int64) * (2 * H) + i
    if CODES is None:
        gate = tl.load(GU + index, i < H, 0.).to(tl.float32)
        up = tl.load(GU + index + H, i < H, 0.).to(tl.float32)
    else:
        gate = _load_plane(GU, CODES, 2 * row.to(tl.int64), i, H)
        up = _load_plane(GU, CODES, 2 * row.to(tl.int64) + 1, i, H)
    if ACT == "silu":
        s = tl.sigmoid(gate)
        a = gate * s
        da = s * (1. + gate * (1. - s))
    elif ACT == "gelu":
        cdf = .5 * (1. + tl.erf(gate * .7071067811865476))
        a = gate * cdf
        da = cdf + gate * .3989422804014327 * tl.exp(-.5 * gate * gate)
    elif ACT == "relu":
        a = tl.maximum(gate, 0.)
        da = (gate > 0.).to(tl.float32)
    else:
        s = tl.sigmoid(gate)
        g = libdevice.tanh(gate * .25)
        u = libdevice.tanh(up * .04)
        a = 4. * g * s
        da = (1. - g * g) * s + a * (1. - s)
        up = 25. * u
    if DY is not None:
        dy = tl.load(DY + offset, i < H, 0.).to(tl.float32)
        du = dy * a
        if ACT == "situ":
            du *= 1. - u * u
        tl.store(DGU + index, dy * up * da, i < H)
        tl.store(DGU + index + H, du, i < H)
    else:
        product = a * up
        if P is not None:
            values = tl.reshape(product, (TILE // 32, 32))
            inv, scale = _mxfp8_scale(tl.max(tl.abs(values), 1).to(tl.uint32, bitcast=True))
            data = (values * inv[:, None]).to(tl.float8e4nv)
            groups = tl.cdiv(H, 32)
            j = tl.program_id(1) * (TILE // 32) + tl.arange(0, TILE // 32)
            tl.store(P + row.to(tl.int64) * groups * 32 + i, tl.reshape(data, (TILE,)), i < groups * 32)
            tl.store(S + row.to(tl.int64) * groups + j, scale, j < groups)
            if MX_FORWARD:
                factor = (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
                product = tl.reshape(data.to(tl.float32) * factor[:, None], (TILE,))
        tl.store(Y + offset, product, i < H)


@triton.jit
def _decode(P, S, Y, H, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    tl.store(Y + row * H + i, _load_plane(P, S, row, i, H), i < H)


@triton_op("rtx::glu_unpack_hidden", mutates_args={})
def _unpack_bytes(data: Tensor, scales: Tensor, h: int) -> Tensor:
    m = data.size(0)
    groups = (h + 31) // 32
    if (h <= 0 or m <= 0 or data.shape != (m, 32 * groups) or scales.shape != (m, groups)
            or not data.is_cuda or scales.device != data.device
            or any(t.dtype != torch.uint8 or not t.is_contiguous() for t in (data, scales))):
        raise ValueError("expected contiguous CUDA MXFP8 bytes and one scale per block")
    out = data.new_empty((m, h), dtype=torch.bfloat16)
    with torch.cuda.device(data.device.index):
        wrap_triton(_decode)[(m, triton.cdiv(h, 512))](data.view(torch.float8_e4m3fn), scales, out, h, 512)
    return out


def unpack_hidden(data, scales, h):
    # The dispatcher sees the physical bytes, including during schema checks
    # which otherwise attempt unsupported CUDA arithmetic on FP8 tensors.
    return _unpack_bytes(data.view(torch.uint8), scales, h)


def _validate_projection(gu, activation):
    if (gu.ndim != 2 or not gu.is_cuda or gu.dtype != torch.bfloat16 or not gu.is_contiguous()
            or not gu.numel() or gu.size(1) % 2 or activation not in ("silu", "relu", "gelu", "situ")):
        raise ValueError("expected a contiguous CUDA BF16 [M, 2H] projection and a supported GLU")


@triton_op("rtx::glu_product", mutates_args={})
def _product(gu: Tensor, activation: str, pack: bool, mx_forward: bool) -> tuple[Tensor, Tensor, Tensor]:
    _validate_projection(gu, activation)
    if mx_forward and not pack:
        raise ValueError("MXFP8 forward requires packing")
    m, h = gu.size(0), gu.size(1) // 2
    y = gu.new_empty((m, h))
    groups = (h + 31) // 32 if pack else 0
    data = gu.new_empty((m, groups * 32), dtype=torch.float8_e4m3fn)
    scales = gu.new_empty((m, groups), dtype=torch.uint8)
    with torch.cuda.device(gu.device.index):
        wrap_triton(_gate)[(m, triton.cdiv(h, 512))](
            gu, y, data if pack else None, scales if pack else None, None, None,
            h, activation, mx_forward, 512, None)
    return y, data, scales


@triton_op("rtx::glu_product_grad", mutates_args={})
def _product_grad(gu: Tensor, dy: Tensor, activation: str) -> Tensor:
    _validate_projection(gu, activation)
    m, h = gu.size(0), gu.size(1) // 2
    if (dy.shape != (m, h) or dy.device != gu.device or dy.dtype != gu.dtype or not dy.is_contiguous()):
        raise ValueError("expected a contiguous BF16 gradient [M, H] on the projection device")
    out = torch.empty_like(gu)
    with torch.cuda.device(gu.device.index):
        wrap_triton(_gate)[(m, triton.cdiv(h, 512))](
            gu, None, None, None, dy, out, h, activation, False, 512, None)
    return out


@triton_op("rtx::glu_packed_product_grad", mutates_args={})
def _packed_product_grad(data: Tensor, codes: Tensor, dy: Tensor, activation: str) -> Tensor:
    m, h = dy.shape
    g = (h + 31) // 32
    if (not m or not h or not dy.is_cuda or dy.dtype != torch.bfloat16 or not dy.is_contiguous()
            or data.shape != (2*m, g*32) or codes.shape != (2*m, g)
            or any(t.device != dy.device or not t.is_contiguous() or t.dtype != torch.uint8
                   for t in (data, codes)) or activation not in ("silu", "relu", "gelu")):
        raise ValueError("invalid packed GLU preactivations or gradient")
    out = dy.new_empty((m, 2*h))
    with torch.cuda.device(dy.device.index):
        wrap_triton(_gate)[(m, triton.cdiv(h, 512))](
            data.view(torch.float8_e4m3fn), None, None, None, dy, out, h, activation, False, 512, codes)
    return out


class _GLUDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu, weight, activation, mx_forward, mx_save):
        need_gu, need_w = ctx.needs_input_grad[:2]
        y, data, codes = _product(gu, activation, mx_forward or (need_w and mx_save), mx_forward)
        ctx.activation = activation
        ctx.h = weight.size(1)
        ctx.save_for_backward(gu if need_gu else None, weight if need_gu else None,
                              (data if mx_save else y) if need_w else None,
                              codes if need_w and mx_save else None)
        return torch.nn.functional.linear(y, weight)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        gu, weight, data, codes = ctx.saved_tensors
        dgu = dw = None
        if gu is not None:
            dgu = _product_grad(gu, dy @ weight, ctx.activation)
        if data is not None:
            hidden = data if codes is None else unpack_hidden(data, codes, ctx.h)
            dw = dy.T @ hidden
        return dgu, dw, None, None, None


def glu_down(gate_up: Tensor, down_weight: Tensor, *, activation: str = "silu",
             hidden_dtype: str = "bf16", backward_state: str | None = None) -> Tensor:
    """Apply a GLU to BF16 [..., 2H] projections, followed by a BF16 [O, H] linear.

    hidden_dtype chooses BF16 or MXFP8 rounding before the down projection.
    backward_state defaults to this format and selects storage for its weight
    gradient. Gate and up derivatives use the original projection inputs.
    SiTU uses gate and linear caps 4 and 25 respectively.
    """
    if backward_state is None:
        backward_state = hidden_dtype
    if activation not in ("silu", "gelu", "relu", "situ"):
        raise ValueError("expected silu, gelu, relu or situ")
    if hidden_dtype not in ("bf16", "mxfp8") or backward_state not in ("bf16", "mxfp8"):
        raise ValueError("hidden_dtype and backward_state must be bf16 or mxfp8")
    if (gate_up.ndim < 2 or down_weight.ndim != 2 or not gate_up.numel() or not down_weight.numel()
            or gate_up.size(-1) != 2 * down_weight.size(1)):
        raise ValueError("expected nonempty gate_up [..., 2H] and down_weight [O, H]")
    if not gate_up.is_cuda or gate_up.device != down_weight.device:
        raise ValueError("glu_down requires colocated CUDA tensors")
    if gate_up.dtype != torch.bfloat16 or down_weight.dtype != torch.bfloat16:
        raise TypeError("glu_down requires BF16 operands")
    gu = gate_up.reshape(-1, gate_up.size(-1)).contiguous()
    y = _GLUDown.apply(gu, down_weight, activation, hidden_dtype == "mxfp8", backward_state == "mxfp8")
    return y.view(*gate_up.shape[:-1], down_weight.size(0))


@torch.library.custom_op("rtx::glu_with_state", mutates_args=(), device_types="cuda")
def _with_state(x: Tensor, weight: Tensor, activation: str, fmt: str, key: str,
                state: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    from ._glu_inductor import LAUNCHERS
    out, scales, data, codes = _with_state_fake(x, weight, activation, fmt, key, state)
    with torch.cuda.device(x.device):
        saved = (data, codes) if state == "mxfp8" else data
        LAUNCHERS[(activation, fmt, key)](
            x.view(out.size(0), -1), weight, out=out, scales=scales, save_gu=saved)
    return out, scales, data, codes


@_with_state.register_fake
def _with_state_fake(x, weight, activation, fmt, key, state):
    from .glu import _glu_fake
    if state not in ("mxfp8", "bf16"):
        raise ValueError("saved GLU requires bf16 or mxfp8 state")
    out, scales = _glu_fake(x, weight, activation, fmt, key)
    m, h = out.size(0), weight.size(0) // 2
    if state == "mxfp8":
        g = (h + 31) // 32
        return (out, scales, x.new_empty((2*m, 32*g), dtype=torch.float8_e4m3fn),
                x.new_empty((2*m, g), dtype=torch.uint8))
    return out, scales, x.new_empty((m, 2*h)), x.new_empty((0,), dtype=torch.uint8)


@torch.compiler.assume_constant_result
def _backward_key(m, n, k):
    from .fp8_bwd import _default_bwd_config, _intern_bwd_config
    from .kernels.mxfp8 import MXFP8Problem
    return _intern_bwd_config(_default_bwd_config(MXFP8Problem(m, n, k)))


@torch.compiler.allow_in_graph
def saved_glu(*args):
    # Let AOT trace the dense dequantization tangent, as for the Q/K prologue.
    return SavedGLU.apply(*args)


class SavedGLU(torch.autograd.Function):
    """A standalone gate has no down projection. Save its two preactivations."""
    @staticmethod
    def forward(ctx, x, weight, activation, fmt, key, state):
        y, scales, data, codes = _with_state(x, weight, activation, fmt, key, state)
        ctx.save_for_backward(x, weight, data, codes if state == "mxfp8" else None)
        ctx.activation = activation
        ctx.key = _backward_key(y.size(0), weight.size(0), x.size(-1))
        shape = (*x.shape[:-1], weight.size(0) // 2)
        if fmt == "bf16":
            return y.view(shape)
        from .formats.qk_mxfp8 import make_qk_mxfp8_tensor
        return make_qk_mxfp8_tensor(y.view(shape), scales.view(*shape[:-1], -1), x.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from .fp8_bwd import (_mxfp8_bwd_compiler_visible, _mxfp8_dx_compiler_visible,
                              _mxfp8_dw_compiler_visible)
        x, w, data, codes = ctx.saved_tensors
        x2 = x.view(-1, x.size(-1))
        h = w.size(0) // 2
        dy = dy.reshape(-1, h).contiguous()
        dp = (_product_grad(data, dy, ctx.activation) if codes is None else
              _packed_product_grad(data.view(torch.uint8), codes, dy, ctx.activation))
        dx = dw = None
        if all(ctx.needs_input_grad[:2]):
            dx, dw = _mxfp8_bwd_compiler_visible(dp, x2, w, ctx.key)
        elif ctx.needs_input_grad[0]:
            dx = _mxfp8_dx_compiler_visible(dp, x2, w, ctx.key)
        else:
            dw = _mxfp8_dw_compiler_visible(dp, x2, w, ctx.key)
        return None if dx is None else dx.view_as(x), dw, None, None, None, None
