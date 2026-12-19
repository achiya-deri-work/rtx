"""Gated products with a selectable saved representation for the down weight VJP."""

import torch
from torch import Tensor
from torch.library import custom_op

from .kernels.mxfp8_saved import Product, Unpack, VectorSiLU, launch


@custom_op("rtx::glu_unpack_hidden", mutates_args=(), device_types="cuda")
def _unpack_bytes(data: Tensor, scales: Tensor, h: int) -> Tensor:
    m = data.size(0)
    groups = (h + 31) // 32
    if (h <= 0 or m <= 0 or data.shape != (m, 32 * groups) or scales.shape != (m, groups)
            or not data.is_cuda or scales.device != data.device
            or any(t.dtype != torch.uint8 or not t.is_contiguous() for t in (data, scales))):
        raise ValueError("expected contiguous CUDA MXFP8 bytes and one scale per block")
    out = data.new_empty((m, h), dtype=torch.bfloat16)
    launch(Unpack() if h % 32 == 0 and data.data_ptr() % 4 == 0 else Product("decode"), m, h, data, scales, out)
    return out


def unpack_hidden(data, scales, h):
    # The dispatcher sees the physical bytes, including during schema checks
    # which otherwise attempt unsupported CUDA arithmetic on FP8 tensors.
    return _unpack_bytes(data.view(torch.uint8), scales, h)


def _validate_projection(gu, activation):
    if (gu.ndim != 2 or not gu.is_cuda or gu.dtype != torch.bfloat16 or not gu.is_contiguous()
            or not gu.numel() or gu.size(1) % 2 or activation not in ("silu", "relu", "gelu", "situ")):
        raise ValueError("expected a contiguous CUDA BF16 [M, 2H] projection and a supported GLU")


def _product_kernel(activation, x, h, packed=False, mx_forward=False, dy=None):
    backward = dy is not None
    # A packed forward reduction needs a complete warp of four-wide loads.
    threads = 256 if h % 1024 == 0 else 128
    rows_first = x.size(0) > 65535
    if (activation == "silu" and h % (32 if backward else 128) == 0
            and x.data_ptr() % (4 if backward and packed else 8) == 0
            and (not backward or dy.data_ptr() % 8 == 0)
            and (not rows_first or h <= 65535 * threads * 4)):
        return VectorSiLU(backward, packed, mx_forward, threads, rows_first)
    return Product(activation, backward=backward, packed=packed, mx_forward=mx_forward)


@custom_op("rtx::glu_product", mutates_args=(), device_types="cuda")
def _product(gu: Tensor, activation: str, pack: bool, mx_forward: bool) -> tuple[Tensor, Tensor, Tensor]:
    _validate_projection(gu, activation)
    if mx_forward and not pack:
        raise ValueError("MXFP8 forward requires packing")
    m, h = gu.size(0), gu.size(1) // 2
    y = gu.new_empty((m, h))
    groups = (h + 31) // 32 if pack else 0
    data = gu.new_empty((m, groups * 32), dtype=torch.float8_e4m3fn)
    scales = gu.new_empty((m, groups), dtype=torch.uint8)
    launch(_product_kernel(activation, gu, h, pack, mx_forward), m, h, gu, y, *((data, scales) if pack else ()))
    return y, data, scales


@custom_op("rtx::glu_product_grad", mutates_args=(), device_types="cuda")
def _product_grad(gu: Tensor, dy: Tensor, activation: str) -> Tensor:
    _validate_projection(gu, activation)
    m, h = gu.size(0), gu.size(1) // 2
    if (dy.shape != (m, h) or dy.device != gu.device or dy.dtype != gu.dtype or not dy.is_contiguous()):
        raise ValueError("expected a contiguous BF16 gradient [M, H] on the projection device")
    out = torch.empty_like(gu)
    launch(_product_kernel(activation, gu, h, dy=dy), m, h, gu, dy, out)
    return out


@custom_op("rtx::glu_packed_product_grad", mutates_args=(), device_types="cuda")
def _packed_product_grad(data: Tensor, codes: Tensor, dy: Tensor, activation: str) -> Tensor:
    m, h = dy.shape
    g = (h + 31) // 32
    if (not m or not h or not dy.is_cuda or dy.dtype != torch.bfloat16 or not dy.is_contiguous()
            or data.shape != (2*m, g*32) or codes.shape != (2*m, g)
            or any(t.device != dy.device or not t.is_contiguous() or t.dtype != torch.uint8
                   for t in (data, codes)) or activation not in ("silu", "relu", "gelu")):
        raise ValueError("invalid packed GLU preactivations or gradient")
    out = dy.new_empty((m, 2*h))
    launch(_product_kernel(activation, data, h, packed=True, dy=dy), m, h, data, dy, out, codes)
    return out


@_unpack_bytes.register_fake
def _unpack_fake(data, scales, h):
    return data.new_empty((data.size(0), h), dtype=torch.bfloat16)


@_product.register_fake
def _product_fake(gu, activation, pack, mx_forward):
    m, h = gu.size(0), gu.size(1) // 2
    groups = (h + 31) // 32 if pack else 0
    return (gu.new_empty((m, h)), gu.new_empty((m, groups * 32), dtype=torch.float8_e4m3fn),
            gu.new_empty((m, groups), dtype=torch.uint8))


@_product_grad.register_fake
def _grad_fake(gu, dy, activation):
    return torch.empty_like(gu)


@_packed_product_grad.register_fake
def _packed_grad_fake(data, codes, dy, activation):
    return dy.new_empty((dy.size(0), 2 * dy.size(1)))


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


@torch.library.custom_op("rtx::selected_glu_state", mutates_args=(), device_types="cuda",
                         tags=(torch.Tag.cudagraph_unsafe,))
def _selected(x: Tensor, weight: Tensor, activation: str, fmt: str, key: str,
              state: str) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    from ._execution_plan_token import PLAN_TOKEN_BYTES, write_plan_token
    from ._glu_autotune import training_keys
    forward, backward = training_keys(x.view(-1, x.size(-1)), weight, activation, fmt, key, state)
    token = torch.empty(PLAN_TOKEN_BYTES, device="cpu", dtype=torch.uint8)
    write_plan_token(token, backward)
    return (*_with_state(x, weight, activation, fmt, forward, state), token)


@_selected.register_fake
def _selected_fake(x, weight, activation, fmt, key, state):
    from ._execution_plan_token import PLAN_TOKEN_BYTES
    return (*_with_state_fake(x, weight, activation, fmt, key, state),
            torch.empty(PLAN_TOKEN_BYTES, device="cpu", dtype=torch.uint8))


@torch.library.custom_op("rtx::selected_glu_grad", mutates_args=(), device_types="cuda",
                         tags=(torch.Tag.cudagraph_unsafe,))
def _selected_grad(dp: Tensor, x: Tensor, weight: Tensor, token: Tensor) -> tuple[Tensor, Tensor]:
    from ._execution_plan_token import read_plan_token
    from .fp8_bwd import _launch_bwd_out
    dx, dw = torch.empty_like(x), torch.empty_like(weight)
    with torch.cuda.device(x.device):
        _launch_bwd_out(dp, x, weight, read_plan_token(token), dx, dw)
    return dx, dw


@_selected_grad.register_fake
def _selected_grad_fake(dp, x, weight, token):
    return torch.empty_like(x), torch.empty_like(weight)


@torch.compiler.allow_in_graph
def saved_glu(*args):
    # Let AOT trace the dense dequantization tangent, as for the Q/K prologue.
    return SavedGLU.apply(*args)


class SavedGLU(torch.autograd.Function):
    """A standalone gate has no down projection. Save its two preactivations."""
    @staticmethod
    def forward(ctx, x, weight, activation, fmt, key, state, backward, selected):
        if selected:
            y, scales, data, codes, token = _selected(x, weight, activation, fmt, key, state)
        else:
            y, scales, data, codes = _with_state(x, weight, activation, fmt, key, state)
            token = None
        ctx.save_for_backward(x, weight, data, codes if state == "mxfp8" else None, token)
        ctx.activation = activation
        ctx.key = (backward if backward and all(ctx.needs_input_grad[:2]) else
                   _backward_key(y.size(0), weight.size(0), x.size(-1)))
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
        x, w, data, codes, token = ctx.saved_tensors
        x2 = x.view(-1, x.size(-1))
        h = w.size(0) // 2
        dy = dy.reshape(-1, h).contiguous()
        dp = (_product_grad(data, dy, ctx.activation) if codes is None else
              _packed_product_grad(data.view(torch.uint8), codes, dy, ctx.activation))
        dx = dw = None
        if all(ctx.needs_input_grad[:2]):
            dx, dw = (_mxfp8_bwd_compiler_visible(dp, x2, w, ctx.key) if token is None else
                      _selected_grad(dp, x2, w, token))
        elif ctx.needs_input_grad[0]:
            dx = _mxfp8_dx_compiler_visible(dp, x2, w, ctx.key)
        else:
            dw = _mxfp8_dw_compiler_visible(dp, x2, w, ctx.key)
        return None if dx is None else dx.view_as(x), dw, None, None, None, None, None, None
