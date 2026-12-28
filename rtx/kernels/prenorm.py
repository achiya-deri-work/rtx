"""FP32 RMS normalization and training activation packing on SM12x."""

import triton
import triton.language as tl


@triton.jit
def inverse_rms(
    X, R, M: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    x = tl.load(X + rows[:, None] * K + cols[None, :], (rows[:, None] < M) & (cols[None, :] < K), 0).to(
        tl.float32
    )
    inv = tl.rsqrt(tl.sum(x * x, 1) / K + EPS)
    tl.store(R + rows, inv, rows < M)


@triton.jit
def _mx_pack(values, Q, S, i, j, M: tl.constexpr, K: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    grouped = tl.reshape(values, (TM, TK // 32, 32))
    peak = tl.max(tl.abs(grouped).to(tl.int32, bitcast=True), 2)
    # Use the MXFP8 round-up rule, including scale code zero for zero blocks.
    code = tl.maximum((peak >> 23) - 8 + ((peak & 0x7FFFFF) > 0x600000), 0)
    inv = ((254 - tl.maximum(1, code)) << 23).to(tl.float32, bitcast=True)
    nonfinite = peak > 0x7F800000
    code = tl.where(nonfinite, 255, code)
    inv = tl.where(nonfinite, 0.0, inv)
    packed = tl.reshape((grouped * inv[:, :, None]).to(tl.float8e4nv), (TM, TK))
    rows = i * TM + tl.arange(0, TM)
    cols = j * TK + tl.arange(0, TK)
    blocks = j * (TK // 32) + tl.arange(0, TK // 32)
    tl.store(Q + rows[:, None] * K + cols[None, :], packed, (rows[:, None] < M) & (cols[None, :] < K))
    tl.store(
        S + rows[:, None] * (K // 32) + blocks[None, :],
        code,
        (rows[:, None] < M) & (blocks[None, :] < K // 32),
    )


@triton.jit
def _nv_candidate(a, b, scale):
    inv = tl.div_rn(128.0, scale)
    data, da, db = tl.inline_asm_elementwise(
        """
        {
        .reg .b8 q;
        .reg .b16 packed, lo, hi;
        .reg .b32 h;
        cvt.rn.satfinite.e2m1x2.f32 q, $4, $3;
        mov.b16 packed, {q, 0};
        cvt.rn.f16x2.e2m1x2 h, q;
        mov.b32 {lo, hi}, h;
        cvt.f32.f16 $1, lo;
        cvt.f32.f16 $2, hi;
        cvt.u32.u16 $0, packed;
        }
        """,
        constraints="=r,=f,=f,f,f",
        args=(a * inv, b * inv),
        dtype=(tl.uint32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )
    factor = scale * (1.0 / 128.0)
    ea = a - da * factor
    eb = b - db * factor
    return data, tl.sum(ea * ea + eb * eb, 2)


@triton.jit
def _nv_pack(values, Q, S, i, j, M: tl.constexpr, K: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    a, b = tl.split(tl.reshape(values, (TM, TK // 16, 8, 2)))
    peak = tl.max(tl.maximum(tl.abs(a), tl.abs(b)), 2) * 128
    s6 = tl.clamp(peak * (1.0 / 6.0), 0.015625, 448.0).to(tl.float8e4nv)
    s4 = tl.clamp(peak * 0.25, 0.015625, 448.0).to(tl.float8e4nv)
    q6, e6 = _nv_candidate(a, b, s6.to(tl.float32)[:, :, None])
    q4, e4 = _nv_candidate(a, b, s4.to(tl.float32)[:, :, None])
    choose_four = e4 < e6
    packed = tl.reshape(tl.where(choose_four[:, :, None], q4, q6), (TM, TK // 2))
    code = tl.where(choose_four, s4.to(tl.uint8, bitcast=True), s6.to(tl.uint8, bitcast=True))
    rows = i * TM + tl.arange(0, TM)
    bytes_ = j * (TK // 2) + tl.arange(0, TK // 2)
    blocks = j * (TK // 16) + tl.arange(0, TK // 16)
    tl.store(
        Q + rows[:, None] * (K // 2) + bytes_[None, :],
        packed,
        (rows[:, None] < M) & (bytes_[None, :] < K // 2),
    )
    # SM120's native (128 rows, 128 reductions) scale tile.
    row = rows[:, None]
    block = blocks[None, :]
    offsets = ((row // 128) * (K // 128) + block // 8) * 1024
    offsets += (block // 4 % 2) * 512 + (row % 32) * 16
    offsets += (row // 32 % 4) * 4 + block % 4
    tl.store(S + offsets, code, (row < M) & (block < K // 16))


@triton.jit
def pack_both(
    X,
    Gain,
    R,
    Q,
    S,
    QT,
    ST,
    F,
    M: tl.constexpr,
    K: tl.constexpr,
    STORAGE_M: tl.constexpr,
    EPS: tl.constexpr,
    IS_NV: tl.constexpr,
    SINGLE: tl.constexpr,
    SAVE_TRANSPOSE: tl.constexpr,
    TM: tl.constexpr,
    TK: tl.constexpr,
):
    i, j = tl.program_id(0), tl.program_id(1)
    rows = i * TM + tl.arange(0, TM)
    cols = j * TK + tl.arange(0, TK)
    x = tl.load(X + rows[:, None] * K + cols[None, :], (rows[:, None] < M) & (cols[None, :] < K), 0).to(
        tl.float32
    )
    if SINGLE:
        inv = tl.rsqrt(tl.sum(x * x, 1) / K + EPS)
        tl.store(R + rows, inv, rows < M)
    else:
        inv = tl.load(R + rows, rows < M, 0)
    gain = tl.load(Gain + cols, cols < K, 0)
    values = (x * inv[:, None]) * gain[None, :]
    if IS_NV:
        _nv_pack(values, Q, S, i, j, M, K, TM, TK)
        if SAVE_TRANSPOSE:
            _nv_pack(tl.trans(values), QT, ST, j, i, K, STORAGE_M, TK, TM)
        if i == 0 and j == 0:
            tl.store(F, 1.0 / 128.0)
            tl.store(F + 1, 1.0 / 1024.0)
    else:
        _mx_pack(values, Q, S, i, j, M, K, TM, TK)
        if SAVE_TRANSPOSE:
            _mx_pack(tl.trans(values), QT, ST, j, i, K, STORAGE_M, TK, TM)


@triton.jit
def norm_dx(X, Gain, R, DZ, DX, M: tl.constexpr, K: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, COLS)
    offset = row * K + cols
    x = tl.load(X + offset, cols < K, 0).to(tl.float32)
    dz = tl.load(DZ + offset, cols < K, 0).to(tl.float32)
    gain = tl.load(Gain + cols, cols < K, 0)
    rms_inv = tl.load(R + row)
    scaled = x * rms_inv
    z = dz * gain
    correction = tl.sum(z * scaled, 0) / K
    tl.store(DX + offset, (z - scaled * correction) * rms_inv, cols < K)


@triton.jit
def norm_dx_dgain_part(
    X, Gain, R, DZ, DX, PART, K: tl.constexpr, TM: tl.constexpr
):
    # Each program visits TM complete rows. Preserve norm_dx's FP32 row
    # reduction while accumulating gain partials from the same two loads.
    cols = tl.arange(0, K)
    gain = tl.load(Gain + cols)
    partial = tl.full((K,), 0, tl.float32)
    block = tl.program_id(0)
    for i in tl.range(0, TM):
        row = block * TM + i
        idx = row * K + cols
        x = tl.load(X + idx).to(tl.float32)
        dz = tl.load(DZ + idx).to(tl.float32)
        inv = tl.load(R + row)
        scaled = x * inv
        z = dz * gain
        correction = tl.sum(z * scaled, 0) / K
        partial += scaled * dz
        tl.store(DX + idx, (z - scaled * correction) * inv)
    tl.store(PART + block * K + cols, partial)


@triton.jit
def norm_dgain_part(
    X, R, DZ, PART, M: tl.constexpr, K: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr
):
    i, j = tl.program_id(0), tl.program_id(1)
    rows = i * TM + tl.arange(0, TM)
    cols = j * TK + tl.arange(0, TK)
    idx = rows[:, None] * K + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(X + idx, valid, 0).to(tl.float32)
    dz = tl.load(DZ + idx, valid, 0).to(tl.float32)
    inv = tl.load(R + rows, rows < M, 0)
    part = tl.sum((x * inv[:, None]) * dz, 0)
    tl.store(PART + i * K + cols, part, cols < K)


@triton.jit
def norm_dgain_sum(PART, DG, PARTS: tl.constexpr, K: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    cols = tl.program_id(0) * TK + tl.arange(0, TK)
    local = tl.arange(0, TM)
    summed = tl.full((TM, TK), 0, tl.float32)
    for start in range(tl.cdiv(PARTS, TM)):
        rows = start * TM + local
        idx = rows[:, None] * K + cols[None, :]
        summed += tl.load(PART + idx, (rows[:, None] < PARTS) & (cols[None, :] < K), 0)
    tl.store(DG + cols, tl.sum(summed, 0), cols < K)
