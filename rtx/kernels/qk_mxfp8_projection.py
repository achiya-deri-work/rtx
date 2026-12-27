"""Private output-projection dgrad with optional MXFP8 packing and delta reduction."""

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from .qk_mxfp8_output import check_output, load_output
from .qk_prologue import _amax_bits, _mxfp8_scale


@triton.jit
def _projection_dgrad(
    GRAD, WEIGHT, DO, DO_MX, DO_S, GRAD_DESC, WEIGHT_DESC, rows,
    IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, CU=None,
    MAX_SEQ: tl.constexpr = 0, SQUARE: tl.constexpr = False,
    O=None, DELTA=None, HEAD_DIM: tl.constexpr = 0, DECODED: tl.constexpr = False, ZERO=None,
    HEAD_MAJOR: tl.constexpr = False, OS=None, CORR=None,
):
    program = tl.program_id(0)
    row_tiles = tl.cdiv(rows, M) if CU is None else tl.cdiv(MAX_SEQ, M)
    col_tiles: tl.constexpr = tl.cdiv(OUT_FEATURES, N)
    group = program // (8 * col_tiles)
    first_row_tile = group * 8
    group_rows = tl.minimum(row_tiles - first_row_tile, 8)
    row_start = (first_row_tile + program % (8 * col_tiles) % group_rows) * M
    col_start = program % (8 * col_tiles) // group_rows * N
    end = rows
    if CU is not None:
        batch = tl.program_id(1)
        row_start += tl.load(CU + batch)
        end = tl.load(CU + batch + 1)
        if row_start >= end:
            return
    row = row_start + tl.arange(0, M)
    col = col_start + tl.arange(0, N)
    reduction = tl.arange(0, K)

    acc = tl.full((M, N), 0., tl.float32)
    for start in range(0, IN_FEATURES, K):
        if GRAD_DESC is not None:
            grad = GRAD_DESC.load([row_start, start])
            weight = WEIGHT_DESC.load([start, col_start])
        else:
            k = start + reduction
            grad = tl.load(
                GRAD + row[:, None].to(tl.int64) * IN_FEATURES + k[None, :],
                (row[:, None] < end) & (k[None, :] < IN_FEATURES), 0.,
            )
            weight = tl.load(
                WEIGHT + k[:, None].to(tl.int64) * OUT_FEATURES + col[None, :],
                (k[:, None] < IN_FEATURES) & (col[None, :] < OUT_FEATURES), 0.,
            )
        acc = tl.dot(grad, weight, acc)

    # Round before packing or reducing to match the materialized dO path.
    wide = acc.to(tl.bfloat16)
    offset = row[:, None].to(tl.int64) * OUT_FEATURES + col[None, :]
    valid = (row[:, None] < end) & (col[None, :] < OUT_FEATURES)
    if ZERO is not None:
        # One writer per (token, feature), before attention issues atomics.
        tl.store(ZERO + offset, 0., valid)
    if DO is not None:
        tl.store(DO + offset, wide, valid)
    if DO_MX is not None:
        groups = wide.to(tl.float32).reshape(M, N // 32, 32)
        peaks = _amax_bits(groups)
        if SQUARE:
            # TMA may load beyond a ragged sequence; those rows never set its scale.
            peaks = tl.where(row[:, None] < end, peaks, 0)
            square_peaks = tl.max(peaks.reshape(M // 32, 32, N // 32), 1)
            peaks = tl.broadcast_to(square_peaks[:, None, :], (M // 32, 32, N // 32)).reshape(M, N // 32)
        reciprocal, codes = _mxfp8_scale(peaks)
        packed = (groups * reciprocal[:, :, None]).reshape(M, N).to(tl.float8e4nv)
        scale_col = col_start // 32 + tl.arange(0, N // 32)
        scale_offset = row[:, None].to(tl.int64) * (OUT_FEATURES // 32) + scale_col[None, :]
        tl.store(DO_MX + offset, packed, valid)
        tl.store(DO_S + scale_offset, codes,
                 (row[:, None] < end) & (scale_col[None, :] < OUT_FEATURES // 32))

    if DELTA is not None:
        if OS is None:
            out = tl.load(O + offset, valid, 0.).to(tl.float32)
        else:
            out = load_output(O, OS, CORR, row, col_start, row < end, OUT_FEATURES, M, N).to(tl.float32)
        if DECODED:
            # Reconstruct from exactly the bytes used by dP and dV.
            scale = (codes.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            operand = (packed.to(tl.float32).reshape(M, N // 32, 32) * scale[:, :, None]).reshape(M, N)
        else:
            operand = wide.to(tl.float32)
        dots = tl.sum((operand * out).reshape(M, N // HEAD_DIM, HEAD_DIM), 2)
        heads: tl.constexpr = OUT_FEATURES // HEAD_DIM
        head = col_start // HEAD_DIM + tl.arange(0, N // HEAD_DIM)
        if HEAD_MAJOR:
            dot_offset = head[None, :].to(tl.int64) * rows + row[:, None]
        else:
            dot_offset = row[:, None].to(tl.int64) * heads + head[None, :]
        tl.store(DELTA + dot_offset, dots, (row[:, None] < end) & (head[None, :] < heads))

def _projection_shape(grad_output, weight, head_dim, out=None):
    if (grad_output.ndim < 1 or weight.ndim != 2 or grad_output.shape[-1] != weight.shape[0]
            or grad_output.device != weight.device
            or grad_output.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not grad_output.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("Expected contiguous BF16 grad_output[..., K] and weight[K, H*D] on the same device")
    out_features = weight.shape[1]
    if head_dim <= 0 or head_dim % 32 or out_features % head_dim:
        raise ValueError("head_dim must be a positive multiple of 32 that divides weight.shape[1]")
    leading_shape = (*grad_output.shape[:-1], out_features // head_dim)
    if out is not None and (head_dim not in (64, 128) or out.shape != (*leading_shape, head_dim)
                            or out.device != grad_output.device or out.dtype != torch.bfloat16
                            or not out.is_contiguous()):
        raise ValueError("delta reduction requires contiguous BF16 out[..., H, D] with D=64 or 128")
    return leading_shape


def _packed_operands(grad_output, leading_shape, head_dim):
    return (
        grad_output.new_empty((*leading_shape, head_dim), dtype=torch.float8_e4m3fn),
        grad_output.new_empty((*leading_shape, head_dim // 32), dtype=torch.uint8),
    )


def _launch_projection_dgrad(grad_output, weight, do, do_mx, do_s, cu_q, max_q, *, out=None,
                             delta=None, head_dim=0, decoded=False, scratch=None, head_major=False, out_scales=None, out_corr=None,
                             tile=None):
    in_features, out_features = weight.shape
    rows = math.prod(grad_output.shape[:-1])
    if not rows or not out_features:
        return
    m, k = 64, 32
    # For the supported delta widths, every head fits within one column tile.
    n = 128 if out_features % 128 == 0 else 64
    warps, stages = 4, 3
    if tile is not None:
        m, n, k, warps, stages = tile
        if m % 32 or k % 16 or n % head_dim or out_features % n:
            raise ValueError("a projection tile must contain whole heads and token groups")
    grad_desc = weight_desc = None
    # Aligned common widths can use descriptor loads. Pointer loads cover
    # odd reductions, narrow/tail tiles, and offset storage.
    if (in_features and in_features % k == 0 and out_features % n == 0
            and grad_output.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0):
        grad_desc = TensorDescriptor.from_tensor(grad_output.view(rows, in_features), [m, k])
        weight_desc = TensorDescriptor.from_tensor(weight, [k, n])
    square = cu_q is not None
    offsets = cu_q
    grid = (triton.cdiv(rows, m) * triton.cdiv(out_features, n),)
    if square:
        if (do_mx is None or grad_output.ndim != 2 or cu_q.ndim != 1 or cu_q.dtype != torch.int32
                or cu_q.device != grad_output.device or not cu_q.is_contiguous() or max_q <= 0
                or (cu_q.numel() - 1) * max_q < rows):
            raise ValueError("square projection packing requires valid packed THD sequence metadata")
        batch = cu_q.numel() - 1
        if rows == batch * max_q and max_q % m == 0:
            offsets = None  # Every GEMM row tile lies inside one full sequence.
        else:
            grid = (triton.cdiv(max_q, m) * triton.cdiv(out_features, n), batch)
    with torch.cuda.device(grad_output.device.index):
        _projection_dgrad[grid](
            grad_output, weight, do, do_mx, do_s, grad_desc, weight_desc, rows,
            in_features, out_features, m, n, k, offsets, max_q, square,
            out, delta, head_dim, decoded, scratch, head_major, out_scales, out_corr, num_warps=warps, num_stages=stages,
        )


def output_projection_dgrad(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    head_dim: int,
    *,
    pack: bool = True,
    cu_q: torch.Tensor | None = None, max_q: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Multiply ``grad_output[..., K]`` by Linear ``weight[K, H*D]``.

    The BF16 result and optional E4M3 payload have shape ``[..., H, D]``.
    The optional uint8 E8M0 scales have shape ``[..., H, D//32]``.
    Both inputs are contiguous CUDA BF16 tensors on the same device.
    """
    if not grad_output.is_cuda:
        raise ValueError("The projection dgrad kernel requires CUDA inputs")
    leading_shape = _projection_shape(grad_output, weight, head_dim)
    do = grad_output.new_empty((*leading_shape, head_dim))
    do_mx, do_s = _packed_operands(grad_output, leading_shape, head_dim) if pack else (None, None)
    _launch_projection_dgrad(grad_output, weight, do, do_mx, do_s, cu_q, max_q)
    return do, do_mx, do_s


@torch.library.custom_op("rtx::qk_mxfp8_output_projection_dgrad", mutates_args=(), device_types="cuda")
def packed_output_projection_dgrad(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    head_dim: int,
    cu_q: torch.Tensor | None = None, max_q: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """First-order backward primitive with host TMA descriptors built at dispatch."""
    do, do_mx, do_s = output_projection_dgrad(grad_output, weight, head_dim, cu_q=cu_q, max_q=max_q)
    assert do_mx is not None and do_s is not None
    return do, do_mx, do_s


@packed_output_projection_dgrad.register_fake
def _packed_output_projection_dgrad_fake(grad_output, weight, head_dim, cu_q=None, max_q=0):
    leading_shape = _projection_shape(grad_output, weight, head_dim)
    do_mx, do_s = _packed_operands(grad_output, leading_shape, head_dim)
    return grad_output.new_empty((*leading_shape, head_dim)), do_mx, do_s


@torch.library.custom_op("rtx::qk_mxfp8_output_projection_dgrad_delta", mutates_args=(), device_types="cuda")
def packed_output_projection_dgrad_delta(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    head_dim: int,
    cu_q: torch.Tensor | None = None,
    max_q: int = 0,
    decoded: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """First-order dgrad returning E4M3 dO, E8M0 codes, and FP32 delta.

    Delta is ``(BF16(grad_output @ weight) * out).sum(-1)`` per token/head,
    with the product and sum evaluated in FP32 inside the projection tile.
    With decoded=True the reduction uses reconstructed MX dO instead.
    Passing packed THD offsets enables sequence-local 32-by-32 scaling.
    """
    leading_shape = _projection_shape(grad_output, weight, head_dim, out)
    do_mx, do_s = _packed_operands(grad_output, leading_shape, head_dim)
    delta = grad_output.new_empty(leading_shape, dtype=torch.float32)
    _launch_projection_dgrad(
        grad_output, weight, None, do_mx, do_s, cu_q, max_q, out=out, delta=delta, head_dim=head_dim, decoded=decoded,
    )
    return do_mx, do_s, delta


@packed_output_projection_dgrad_delta.register_fake
def _packed_output_projection_dgrad_delta_fake(grad_output, weight, out, head_dim, cu_q=None, max_q=0, decoded=False):
    leading_shape = _projection_shape(grad_output, weight, head_dim, out)
    do_mx, do_s = _packed_operands(grad_output, leading_shape, head_dim)
    return do_mx, do_s, grad_output.new_empty(leading_shape, dtype=torch.float32)


@torch.library.custom_op("rtx::qk_mxfp8_projection_operand_only", mutates_args=(), device_types="cuda")
def projection_operand_only(
    grad_output: torch.Tensor, weight: torch.Tensor, head_dim: int, cu_q: torch.Tensor, max_q: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit only square dO for the matched-delta reference pass."""
    shape = _projection_shape(grad_output, weight, head_dim)
    data, codes = _packed_operands(grad_output, shape, head_dim)
    _launch_projection_dgrad(grad_output, weight, None, data, codes, cu_q, max_q)
    return data, codes


@projection_operand_only.register_fake
def _projection_operand_only_fake(grad_output, weight, head_dim, cu_q, max_q):
    return _packed_operands(grad_output, _projection_shape(grad_output, weight, head_dim), head_dim)


@torch.library.custom_op("rtx::qk_mxfp8_dgrad_zero_dq", mutates_args=(), device_types="cuda")
def dgrad_zero_dq(grad: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, cu: torch.Tensor,
                  bound: int, head_major: bool = False, out_scales: torch.Tensor | None = None,
                  out_corr: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce decoded-dO correction and zero FP32 dQ in the same grid.

    Only the correction changes layout. Paired attention consumes contiguous
    [H,T] statistics while the other schedules consume [T,H].
    """
    d = out.shape[-1]
    if out_scales is None and out_corr is None:
        shape = _projection_shape(grad, weight, d, out)
    else:
        check_output(out, out_scales, out_corr)
        shape = _projection_shape(grad, weight, d)
        if out.shape[:-1] != shape or out.device != grad.device:
            raise ValueError("packed O and projection shapes must match")
    payload, codes = _packed_operands(grad, shape, d)
    delta = grad.new_empty(shape[::-1] if head_major else shape, dtype=torch.float32)
    scratch = grad.new_empty(out.shape, dtype=torch.float32)
    _launch_projection_dgrad(grad, weight, None, payload, codes, cu, bound, out=out, delta=delta,
                             head_dim=d, decoded=True, scratch=scratch, head_major=head_major,
                             out_scales=out_scales, out_corr=out_corr)
    return payload, codes, delta, scratch


@dgrad_zero_dq.register_fake
def _zero_fake(grad, weight, out, cu, bound, head_major=False, out_scales=None, out_corr=None):
    shape = out.shape[:-1]
    return (*_packed_operands(grad, shape, out.shape[-1]),
            grad.new_empty(shape[::-1] if head_major else shape, dtype=torch.float32),
            grad.new_empty(out.shape, dtype=torch.float32))


@torch.library.custom_op("rtx::packed_output_dw_dgrad", mutates_args=(), device_types="cuda")
def packed_output_dw_dgrad(
    grad: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    scales: torch.Tensor,
    cu: torch.Tensor,
    bound: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use dQ storage for FP32 split-K partials before dgrad initializes it."""
    from .qk_mxfp8_output import output_linear

    check_output(out, scales, None)
    d = out.size(2)
    shape = _projection_shape(grad, weight, d)
    if out.shape[:-1] != shape or out.device != grad.device or grad.ndim != 2:
        raise ValueError("packed O and projection shapes must match")
    payload, codes = _packed_operands(grad, shape, d)
    delta = grad.new_empty(shape[::-1], dtype=torch.float32)
    scratch = grad.new_empty(out.shape, dtype=torch.float32)
    op = None
    if (
        weight.size(0) == weight.size(1)
        and grad.data_ptr() % 16 == 0
        and out.data_ptr() % 8 == 0
        and torch.cuda.get_device_capability(grad.device) == (12, 0)
    ):
        from ..runtime import load_kernel_symbol

        op = load_kernel_symbol("qk_output_dw", "schedule")(*grad.shape)
    if op is None:
        dw = output_linear(out, scales, None, grad, True)
    else:
        dw = torch.empty_like(weight)
        load_kernel_symbol("qk_output_dw", "weight_gradient")(op, grad, out, scales, scratch, dw)
    _launch_projection_dgrad(
        grad, weight, None, payload, codes, cu, bound, out=out, delta=delta,
        head_dim=d, decoded=True, scratch=scratch, head_major=True, out_scales=scales,
    )
    return dw, payload, codes, delta, scratch


@packed_output_dw_dgrad.register_fake
def _packed_vjp_fake(grad, weight, out, scales, cu, bound):
    return (torch.empty_like(weight), *_zero_fake(grad, weight, out, cu, bound, True, scales))
