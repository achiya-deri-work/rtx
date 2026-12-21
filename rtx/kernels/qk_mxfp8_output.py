"""Native row-scaled attention O and the optional four-bit refinement reference."""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra.cuda import libdevice

from .._qk_mxfp8_schedule import QUERY_HEADS
from .qk_prologue import _amax_bits, _mxfp8_scale


@triton.jit
def store_output(O, OS, CORR, value, row, valid, M: tl.constexpr, D: tl.constexpr):
    # Preserve the ordinary BF16 rounding boundary in registers. Within a
    # normal binade the four missing BF16 bits are exactly recoverable.
    groups = value.to(tl.bfloat16).to(tl.float32).reshape(M, D // 32, 32)
    inv, codes = _mxfp8_scale(_amax_bits(groups))
    y = (groups * inv[:, :, None]).reshape(M, D)
    bits = y.to(tl.int32, bitcast=True)
    mag = (bits >> 16) & 32767
    # Index the positive E4M7 grid. Subnormals have constant step 2^-13.
    index = tl.where(mag >= (121 << 7), mag - (120 << 7),
                     libdevice.rint(tl.abs(y) * 8192.).to(tl.int32))
    # Round midpoint magnitudes up so the signed correction always fits
    # [-8, 7], including at exponent transitions. Low channel goes first.
    rounded = index + 8
    payload = ((bits >> 24) & 128) | (rounded >> 4)
    lo, hi = tl.split((rounded & 15).reshape(M, D // 2, 2))
    tl.store(O + row[:, None] * D + tl.arange(0, D)[None, :], payload, valid[:, None])
    tl.store(OS + row[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :], codes, valid[:, None])
    tl.store(CORR + row[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :],
             lo | (hi << 4), valid[:, None])


@triton.jit
def load_output(O, OS, CORR, row, col_start, valid, WIDTH: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    # Each tile covers complete scale groups, even when it spans heads.
    base = row[:, None].to(tl.int64) * WIDTH + col_start
    raw = tl.load(O + base + tl.arange(0, N)[None, :], valid[:, None], 0)
    s = tl.load(OS + base // 32 + tl.arange(0, N // 32)[None, :], valid[:, None], 127)
    if CORR is None:
        factor = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        data = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32).reshape(M, N // 32, 32)
        return (data * factor[:, :, None]).reshape(M, N).to(tl.bfloat16)
    else:
        p = raw.to(tl.int32)
        c = tl.load(CORR + base // 2 + tl.arange(0, N // 2)[None, :], valid[:, None], 136)
        code = tl.join(c & 15, c >> 4).reshape(M, N).to(tl.int32)
        index = ((p & 127) << 4) + code - 8
        normal = ((index + (120 << 7)) << 16).to(tl.float32, bitcast=True)
        mag = tl.where(index < 128, index * (1. / 8192.), normal)
        y = (mag.to(tl.int32, bitcast=True) | ((p & 128) << 24)).to(tl.float32, bitcast=True)
        scale = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        return (y.reshape(M, N // 32, 32) * scale[:, :, None]).reshape(M, N).to(tl.bfloat16)


@triton.jit
def _native_projection(O, OS, W, WS, Y, ADD, T, WIDTH: tl.constexpr, EMBED: tl.constexpr,
                       M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    col = tl.program_id(1) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0., tl.float32)
    for block in range(WIDTH // K):
        k = block * K + tl.arange(0, K)
        g = block * (K // 32) + tl.arange(0, K // 32)
        a = tl.load(O + row[:, None] * WIDTH + k[None, :], row[:, None] < T, 0.)
        b = tl.load(W + col[:, None] * WIDTH + k[None, :], col[:, None] < EMBED, 0.)
        sa = tl.load(OS + row[:, None] * (WIDTH // 32) + g[None, :], row[:, None] < T, 127)
        sb = tl.load(WS + col[:, None] * (WIDTH // 32) + g[None, :], col[:, None] < EMBED, 127)
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", acc)
    offset = row[:, None].to(tl.int64) * EMBED + col[None, :]
    valid = (row[:, None] < T) & (col[None, :] < EMBED)
    if ADD is not None:
        acc += tl.load(ADD + offset, valid, 0.).to(tl.float32)
    tl.store(Y + offset, acc, valid)


@triton.jit
def _project(O, OS, CORR, B, Y, ADD, T, WIDTH: tl.constexpr, EMBED: tl.constexpr, DW: tl.constexpr,
             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, FULL: tl.constexpr = False, STATIC_T: tl.constexpr = 0):
    # Forward O @ W.T or dW = dY.T @ O. Both decode only the current
    # operand tile, with a single FP32 accumulator and a BF16 result.
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0., tl.float32)
    if DW:
        # Keep the common encoder trip count visible to the pipeliner.
        for block in range(tl.cdiv(STATIC_T if STATIC_T else T, K)):
            t = block * K + tl.arange(0, K)
            valid = tl.full((K,), True, tl.int1) if FULL else t < T
            o = load_output(O, OS, CORR, t, tl.program_id(1) * N, valid, WIDTH, K, N)
            dy = tl.load(B + t[:, None].to(tl.int64) * EMBED + i[None, :],
                         valid[:, None] & (i[None, :] < EMBED), 0.)
            acc = tl.dot(tl.trans(dy), o, acc)
        tl.store(Y + i[:, None].to(tl.int64) * WIDTH + j[None, :], acc, i[:, None] < EMBED)
    else:
        for block in range(WIDTH // K):
            k = block * K + tl.arange(0, K)
            if OS is None:
                o = tl.load(O + i[:, None].to(tl.int64) * WIDTH + k[None, :], i[:, None] < T, 0.)
            else:
                o = load_output(O, OS, CORR, i, block * K, i < T, WIDTH, M, K)
            w = tl.load(B + j[:, None].to(tl.int64) * WIDTH + k[None, :], j[:, None] < EMBED, 0.)
            acc = tl.dot(o, tl.trans(w), acc)
        offset = i[:, None].to(tl.int64) * EMBED + j[None, :]
        valid = (i[:, None] < T) & (j[None, :] < EMBED)
        if ADD is not None:
            acc += tl.load(ADD + offset, valid, 0.).to(tl.float32)
        tl.store(Y + offset, acc, valid)


def check_output(o, scales, corr):
    if (o.ndim != 3 or o.size(1) not in QUERY_HEADS or o.size(2) not in (64, 128)
            or scales is None
            or scales.shape != (*o.shape[:2], o.size(2) // 32)
            or (corr is not None and corr.shape != (*o.shape[:2], o.size(2) // 2))
            or any(x.dtype != torch.uint8 or x.device != o.device or not x.is_contiguous()
                   for x in (o, scales, corr) if x is not None)):
        raise ValueError("expected packed O bytes, row scales and optional four-bit corrections")


def pack_output_weight(weight):
    """Caller controls lifetime. Training must repack after weight updates."""
    from .qk_mxfp8_packed import pack_value_gradient_operand
    embed, width = weight.shape
    if (weight.dtype != torch.bfloat16 or not weight.is_cuda or not weight.is_contiguous()
            or width % 128 or width <= 0 or embed < 1):
        raise ValueError("expected a contiguous BF16 output weight")
    w = weight.new_empty(weight.shape, dtype=torch.float8_e4m3fn)
    ws = weight.new_empty((embed, width // 32), dtype=torch.uint8)
    groups = embed * (width // 128)
    with torch.cuda.device(weight.device.index):
        wrap_triton(pack_value_gradient_operand)[(triton.cdiv(groups, 16),)](
            weight, w, ws, groups, 128, 16, num_warps=4,
        )
    return w.view(torch.uint8), ws


def _launch_native(o, scales, w, ws, residual):
    embed, width = w.shape
    t = o.size(0)
    y = o.new_empty((t, embed), dtype=torch.bfloat16)
    with torch.cuda.device(o.device.index):
        wrap_triton(_native_projection)[(triton.cdiv(t, 128), triton.cdiv(embed, 128))](
            o.view(torch.float8_e4m3fn), scales, w.view(torch.float8_e4m3fn), ws, y, residual,
            t, width, embed, 128, 128, 64, num_warps=4, num_stages=3,
        )
    return y


@triton_op("rtx::prepacked_output_linear", mutates_args={})
def prepacked_output_linear(o: torch.Tensor, scales: torch.Tensor, w: torch.Tensor,
                            ws: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
    check_output(o, scales, None)
    if (not o.is_cuda or w.ndim != 2 or w.size(1) != o.size(1) * o.size(2) or w.size(0) < 1
            or ws.shape != (w.size(0), w.size(1) // 32)
            or any(x.dtype != torch.uint8 or x.device != o.device or not x.is_contiguous() for x in (w, ws))):
        raise ValueError("invalid prepacked output weight")
    if residual is not None and (residual.shape != (o.size(0), w.size(0)) or residual.dtype != torch.bfloat16
                                 or residual.device != o.device or not residual.is_contiguous()):
        raise ValueError("invalid output projection residual")
    return _launch_native(o, scales, w, ws, residual)


@triton_op("rtx::qk_mxfp8_output_linear", mutates_args={})
def output_linear(o: torch.Tensor, scales: torch.Tensor | None, corr: torch.Tensor | None,
                  operand: torch.Tensor, dw: bool, residual: torch.Tensor | None = None) -> torch.Tensor:
    if scales is None and corr is None:
        # An explicit skip uses identical FP32 accumulation and addition
        # in both storage modes, independent of cuBLAS reduction settings.
        if (dw or residual is None or o.ndim != 3 or o.size(1) not in QUERY_HEADS or o.size(2) not in (64, 128)
                or o.dtype != torch.bfloat16 or not o.is_contiguous()):
            raise ValueError("expected dense BF16 O for the fused residual projection")
    else:
        check_output(o, scales, corr)
    t, h, d = o.shape
    width = h * d
    if (operand.ndim != 2 or operand.dtype != torch.bfloat16 or not operand.is_contiguous()
            or not o.is_cuda or operand.device != o.device
            or (operand.size(0) != t if dw else operand.size(1) != width)):
        raise ValueError("invalid BF16 output projection operand")
    embed = operand.size(1) if dw else operand.size(0)
    rows, cols = (embed, width) if dw else (t, embed)
    if residual is not None and (dw or residual.shape != (rows, cols) or residual.dtype != operand.dtype
                                 or residual.device != o.device or not residual.is_contiguous()):
        raise ValueError("invalid output projection residual")
    if not dw and scales is not None and corr is None:
        w, ws = pack_output_weight(operand)
        return _launch_native(o, scales, w, ws, residual)
    y = operand.new_empty((rows, cols))
    # Narrow dW needs more CTAs over features. Keep the reduction local
    # so partial sums never consume the activation savings.
    # For the 768-wide encoder, double the number of columns decoded
    # together and use two deeper K tiles. Keep the FP32 reduction order.
    full = dw and corr is None and width == embed == 768 and t >= 4096 and t % 128 == 0
    if full:
        m, n, k = 32, 64, 128
    elif dw:
        m, n, k = (64, 32, 64) if width * embed < 1024**2 else (64, 64, 32)
    else:
        m, n, k = 64, 256 if embed >= 512 else 128, 32
    with torch.cuda.device(o.device.index):
        wrap_triton(_project)[(triton.cdiv(rows, m), triton.cdiv(cols, n))](
            o, scales, corr, operand, y, residual, t, width, embed, dw, m, n, k, full,
            STATIC_T=7680 if full and t == 7680 else 0,
            num_warps=4, num_stages=2 if full else 4 if dw else 3,
        )
    return y


@triton.jit
def _restore_o(O, OS, Y, count, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = tl.load(O + index, index < count, 0.)
    group = tl.program_id(0) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    s = tl.load(OS + group, group < count // 32, 127)
    factor = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    y = (p.to(tl.float32).reshape(BLOCK // 32, 32) * factor[:, None]).reshape(BLOCK)
    tl.store(Y + index, y, index < count)


@triton_op("rtx::qk_mxfp8_restore_output", mutates_args={})
def restore_output(o: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Materialize once in backward for a budgeted dW and delta trial."""
    check_output(o, scales, None)
    dense = torch.empty_like(o, dtype=torch.bfloat16)
    with torch.cuda.device(o.device.index):
        wrap_triton(_restore_o)[(triton.cdiv(o.numel(), 4096),)](
            o.view(torch.float8_e4m3fn), scales, dense, o.numel(), 4096, num_warps=4,
        )
    return dense
