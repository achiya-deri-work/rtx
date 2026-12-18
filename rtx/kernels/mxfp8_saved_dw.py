"""Prepare token-axis down dW operands directly from a row-scaled GLU product."""
import triton
import triton.language as tl
import torch


def eligible(m, h, o, config):
    # Complete token blocks only. Use the ordinary decoder for partial blocks,
    # BF16 dW, on-chip quantization and unsupported arithmetic.
    dw = config.dw
    a, b = dw.quant_a, dw.resolved_quant_b()
    return (m % 32 == h % 128 == o % 128 == 0 and dw.backend == "decomposed"
            and a.scale_layout == b.scale_layout and a.scale_layout in ("row_major", "mma128")
            and a.scale_rounding == b.scale_rounding == "infinity"
            and (a.quant_math, a.quant_amax) == (b.quant_math, b.quant_amax) == ("fp32", "fp32"))


@triton.jit
def _store_transposed(X, DATA, CODES, row, col, M: tl.constexpr, NATIVE: tl.constexpr,
                      ROWS: tl.constexpr, COLS: tl.constexpr):
    # Reduce 32 consecutive tokens, independently for each destination feature.
    blocks = tl.reshape(X, (ROWS // 32, 32, COLS))
    peaks = tl.max(tl.abs(blocks).to(tl.int32, bitcast=True), 1)
    exp = (peaks >> 23) - 8 + ((peaks & 0x7fffff) > 0x600000).to(tl.int32)
    code = tl.where(peaks > 0x7f800000, 255, tl.maximum(0, exp))
    inv = ((254 - tl.maximum(1, code)) << 23).to(tl.float32, bitcast=True)
    inv = tl.where(code == 255, 0., inv)
    payload = tl.reshape(blocks * inv[:, None, :], (ROWS, COLS)).to(tl.float8e4nv)
    tl.store(DATA + col[:, None].to(tl.int64) * M + row[None, :], tl.trans(payload))
    group = tl.program_id(1) * (ROWS // 32) + tl.arange(0, ROWS // 32)
    if NATIVE:
        pos = ((col // 128) * (M // 128) * 512 + (col % 32) * 16 + col // 32 % 4 * 4)
        offset = pos[None, :] + (group // 4 * 512 + group % 4)[:, None]
    else:
        offset = col[None, :] * (M // 32) + group[:, None]
    tl.store(CODES + offset, code.to(tl.uint8))


@triton.jit
def _decode_rows(P, S, idx):
    p = tl.load(P + idx).to(tl.float32)
    code = tl.load(S + idx // 32).to(tl.int32)
    factor = tl.where(code == 0, 5.877471754111438e-39, (code << 23).to(tl.float32, bitcast=True))
    factor = tl.where(code == 255, float("nan"), factor)
    # Match DequantizeHidden's BF16 boundary before changing the block axis.
    return (p * factor).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _reblock(DY, P, S, A, B, SA, SB, M: tl.constexpr, H: tl.constexpr, O: tl.constexpr,
             NATIVE: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    # A native split dW can have up to three trailing groups. The grid
    # includes those groups and never reads padding from the saved tensors.
    stride: tl.constexpr = ((M + 127) // 128 * 128) if NATIVE else M
    if tile < O // COLS:
        col = tile * COLS + tl.arange(0, COLS)
        y = tl.full((ROWS, COLS), 0., tl.float32)
        if tl.program_id(1) * ROWS < M:
            y = tl.load(DY + row[:, None].to(tl.int64) * O + col[None, :]).to(tl.float32)
        _store_transposed(y, A, SA, row, col, stride, NATIVE, ROWS, COLS)
    else:
        col = (tile - O // COLS) * COLS + tl.arange(0, COLS)
        hidden = tl.full((ROWS, COLS), 0., tl.float32)
        if tl.program_id(1) * ROWS < M:
            idx = row[:, None].to(tl.int64) * H + col[None, :]
            hidden = _decode_rows(P, S, idx)
        _store_transposed(hidden, B, SB, row, col, stride, NATIVE, ROWS, COLS)


def reblock(dy, data, codes, runner):
    """Write both existing dW operands on the consumer's stream."""
    m, o = dy.shape
    h = data.size(1)
    rows, cols = 32, 64
    _reblock[((o+h)//cols, runner.quantized_a.size(1)//rows)](
        dy, data.view(torch.float8_e4m3fn), codes, runner.quantized_a, runner.quantized_b,
        runner.scales_a.view(torch.uint8), runner.scales_b.view(torch.uint8),
        m, h, o, runner.scales_a.ndim == 3, rows, cols, num_warps=2)


@triton.jit
def _expert_reblock(P, S, B, SB, M: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr):
    # Each expert owns a separate reduction dimension, including its padding.
    base = tl.program_id(2) * M * H
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(0) * 32 + tl.arange(0, 32)
    idx = base + row[:, None] * H + col[None, :]
    hidden = _decode_rows(P, S, idx)
    _store_transposed(hidden, B + base, SB + base // 32, row, col, M, False, ROWS, 32)


def compile_expert_reblock(experts, capacity, h):
    if capacity % 32 or h % 32:
        raise ValueError("expert reblock needs complete block32 operands")
    rows = 128 if capacity % 128 == 0 else 32
    grid = (h // 32, capacity // rows, experts)

    def launch(data, scales, out, out_scales):
        with torch.cuda.device(data.device):
            _expert_reblock[grid](data, scales, out, out_scales, capacity, h, rows, num_warps=4)
    return launch
