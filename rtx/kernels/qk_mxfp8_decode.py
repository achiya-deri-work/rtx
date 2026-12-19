"""One-token decode over cached E4M3 rows with per-row E8M0 scales."""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from .._qk_mxfp8_schedule import QUERY_HEADS
from .qk_mxfp8_output import store_output
from .qk_mxfp8_packed import _store_feature_mx


@triton.jit
def _rows(X, S, row, valid, D: tl.constexpr):
    col = tl.arange(0, D)
    data = tl.load(X + row[:, None] * D + col[None, :], valid[:, None], 0.).to(tl.float32)
    codes = tl.load(S + row[:, None] * (D // 32) + col[None, :] // 32, valid[:, None], 0)
    return data * (codes.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _partial(Q, QS, K, KS, V, VS, PART, STATS, length, capacity, chunks,
             HQ: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr):
    chunk, head = tl.program_id(0), tl.program_id(1)
    pos = chunk * N + tl.arange(0, N)
    valid = pos < length
    # A prefill square and later single-token appends can have different
    # exponents even inside one tile. Always use the stored row's scale.
    row = ((head // HQ) * capacity + pos) * H + (head % HQ) // (HQ // H)
    idx = head + tl.arange(0, 1)
    q = _rows(Q, QS, idx, idx >= 0, D)
    k = _rows(K, KS, row, valid, D)
    scores = tl.sum(q * k, 1) * (1.4426950408889634 / tl.sqrt(float(D)))
    scores = tl.where(valid, scores, -float("inf"))
    m = tl.max(scores, 0)
    p = tl.exp2(scores - m)
    v = _rows(V, VS, row, valid, D)
    acc = tl.sum(p[:, None] * v, 0)
    block = head * chunks + chunk
    tl.store(PART + block * D + tl.arange(0, D), acc)
    tl.store(STATS + block * 2, m)
    tl.store(STATS + block * 2 + 1, tl.sum(p, 0))


@triton.jit
def _merge(PART, STATS, O, OS, CORR, chunks, D: tl.constexpr, N: tl.constexpr):
    head = tl.program_id(0)
    i = tl.arange(0, N)
    block = head * chunks + i
    m = tl.load(STATS + block * 2, i < chunks, -float("inf"))
    s = tl.load(STATS + block * 2 + 1, i < chunks, 0.)
    acc = tl.load(PART + block[:, None] * D + tl.arange(0, D)[None, :], i[:, None] < chunks, 0.)
    f = tl.exp2(m - tl.max(m, 0))
    value = tl.sum(acc * f[:, None], 0) / tl.sum(s * f, 0)
    row = head + tl.arange(0, 1)
    if OS is None:
        tl.store(O + head * D + tl.arange(0, D), value)
    elif CORR is None:
        _store_feature_mx(value[None, :], O, OS, row, row >= 0, D, 1)
    else:
        store_output(O, OS, CORR, value[None, :], row, row >= 0, 1, D)


@triton_op("rtx::mxfp8_cached_decode", mutates_args={})
def cached_decode(q: torch.Tensor, qs: torch.Tensor, k: torch.Tensor, ks: torch.Tensor,
                  v: torch.Tensor, vs: torch.Tensor, length: int, storage: str) -> list[torch.Tensor]:
    b, heads, d = q.shape
    _, capacity, hk, _ = k.shape
    if (heads not in QUERY_HEADS or hk < 1 or heads % hk or d not in (64, 128) or not 1 <= b <= 64
            or not 1 <= length <= capacity <= 8192 or not q.is_cuda
            or k.shape != (b, capacity, hk, d) or v.shape != k.shape
            or qs.shape != (b, heads, d // 32) or ks.shape != (b, capacity, hk, d // 32)
            or vs.shape != ks.shape or storage not in ("bf16", "mxfp8", "square", "mxfp8_residual")
            or any(t.device != q.device or not t.is_contiguous() or t.dtype != torch.uint8
                   for t in (q, qs, k, ks, v, vs))):
        raise ValueError("invalid MXFP8 decode cache or query")
    chunks = triton.cdiv(length, 128)
    partial = q.new_empty((b * heads, chunks, d), dtype=torch.float32)
    stats = q.new_empty((b * heads, chunks, 2), dtype=torch.float32)
    o = torch.empty_like(q, dtype=torch.bfloat16 if storage == "bf16" else torch.uint8)
    scales = None if storage == "bf16" else torch.empty_like(qs)
    corr = q.new_empty((b, heads, d // 2)) if storage == "mxfp8_residual" else None
    fp8 = torch.float8_e4m3fn
    with torch.cuda.device(q.device.index):
        wrap_triton(_partial)[(chunks, b * heads)](
            q.view(fp8), qs, k.view(fp8), ks, v.view(fp8), vs, partial, stats, length,
            capacity, chunks, heads, hk, d, 128, num_warps=4,
        )
        wrap_triton(_merge)[(b * heads,)](
            partial, stats, o.view(fp8) if storage in ("mxfp8", "square") else o,
            scales, corr, chunks, d, triton.next_power_of_2(chunks), num_warps=2,
        )
    return [x for x in (o, scales, corr) if x is not None]
