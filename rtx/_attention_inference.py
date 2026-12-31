"""Forward-only BF16 → MXFP8 attention → BF16 on SM120."""

import torch
import triton
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from .attention import _CUTE_INFERENCE_TILE, _check_arch
from .kernels.attention_inference import pack_kv
from .kernels.qk_mxfp8_packed import packed_forward


def _operand(x, dtype=torch.float8_e4m3fn):
    t = x.numel() // (x.shape[-2] * x.shape[-1])
    h, d = x.shape[-2:]
    return (x.new_empty((t, h, d), dtype=dtype),
            x.new_empty((t, h, d // 32), dtype=torch.uint8))


def _strides(x):
    return (x.stride(0) if x.ndim == 4 else 0, x.stride(-3), x.stride(-2))


def default_tile(nq, h, batch, d, causal):
    # Wider tiles reuse KV across queries. Small causal grids need more blocks.
    narrow = nq < 128 or (causal and (nq * h * batch <= 32768 if d == 64 else nq < 4096))
    return (3 if d == 64 and causal else 1) if narrow else 2


def _cute_source(x):
    # Raw vector loads require four adjacent BF16s and signed 32-bit
    # element offsets. Preserve ordinary SDPA and fused projection views.
    if (x.data_ptr() % 8 or any(s % 4 for s in x.stride()[:-1])
            or sum((n - 1) * s for n, s in zip(x.shape, x.stride())) >= 2**31):
        x = x.clone(memory_format=torch.contiguous_format)
    return x if x.ndim == 4 else x.unsqueeze(0)


def _launch_cute(q, k, v, cu_q, cu_k, nq, nk, causal, scale, *, lse=None, window=(-1, -1), tile=0):
    from .kernels.mx_attention_cute import Forward, Pack, launch

    dense = cu_q is None
    batch = q.size(0) if dense else cu_q.numel() - 1
    cross = nq != nk if dense else cu_q is not cu_k
    if dense:
        # Dense kernels derive sequence starts from the launch bound.
        cu_q = cu_k = q.new_empty(0, dtype=torch.int32)
        if cross:
            cu_k = torch.arange(0, (batch + 1) * nk, nk, device=q.device, dtype=torch.int32)
    h, d = q.shape[-2:]
    kd, ks = _operand(k, torch.uint8)
    vd, vs = _operand(v, torch.uint8)
    pack = Pack(k.size(-2), d, 0, 4, dense=dense, inference=True)
    launch(pack, kd.size(0), nk, batch, _cute_source(k), _cute_source(v), cu_k, kd, ks, vd, vs)
    # One load retrieves the two or four E8M0 codes for a row.
    ks, vs = (x.view(torch.uint16 if d == 64 else torch.uint32) for x in (ks, vs))
    rows = 32 if d == 64 and not causal and nq >= 1024 else 16
    warps, stages = 4, 2
    if window != (-1, -1):
        # 64 and 128 queries per block, with a two-warp alternative for
        # short windows and a deeper K/V pipeline for long windows.
        if tile == 1:
            rows = 16
        elif tile == 2:
            rows = 32
        elif tile == 3:
            rows, warps = 32, 2
        elif tile == 4:
            rows, stages = 16, 3
    raster = int(causal and triton.cdiv(nq, rows * warps) <= 65535)
    op = Forward(k.size(-2), d, causal, 0, rows=rows, warps=warps, stages=stages, defer_value=True, hq=h,
                 cross=cross, inference_scale=scale, dense=dense, write_lse=lse is not None, raster=raster, window=window)
    out = q.new_empty(q.shape)
    launch(op, q.numel() // (h * d), nq, batch, _cute_source(q), cu_k,
           kd, ks, vd, vs, cu_q, out, *((lse,) if lse is not None else ()))
    return out


def prefer_cute(d, causal, scale):
    # D64 bidirectional uses the paired softmax at its default scale.
    # CuTe masks before scaling, so zero and negative scales need Triton.
    return scale > 0 and (d == 128 or causal or scale == 0.125)


def _launch(q, k, v, cu_q, cu_k, nq, nk, causal, scale, *, lse=None, tile=0, window=(-1, -1)):
    if window != (-1, -1) or tile == _CUTE_INFERENCE_TILE or (tile == 0 and prefer_cute(q.size(-1), causal, scale)):
        if scale <= 0:
            raise ValueError("CuTe MXFP8 inference requires a positive scale")
        return _launch_cute(q, k, v, cu_q, cu_k, nq, nk, causal, scale, lse=lse, window=window, tile=tile)
    return _launch_triton(q, k, v, cu_q, cu_k, nq, nk, causal, scale, lse=lse, tile=tile)


def _launch_triton(q, k, v, cu_q, cu_k, nq, nk, causal, scale, *, lse=None, tile=0):
    batch = q.shape[0] if cu_q is None else cu_q.numel() - 1
    h, d = q.shape[-2:]
    g = k.shape[-2]
    kd, ks = _operand(k)
    vd, vs = _operand(v)
    pack_kv[(triton.cdiv(nk, 64), 2 * g, batch)](
        k, v, kd, ks, vd, vs, cu_k, nk, *_strides(k), *_strides(v), g, d, 64, num_warps=4,
    )
    # Encode Q in the consumer. Each query tile has a single owner. K and V
    # are shared between query tiles and grouped heads, so encode them once.
    out = q.new_empty(q.shape)
    k_desc = TensorDescriptor.from_tensor(kd.flatten(1), [64, d])
    v_desc = TensorDescriptor.from_tensor(vd.flatten(1), [64, d])
    qb, qt, qh = _strides(q)
    long_first = tile == 4 and causal and triton.cdiv(nq, 64) <= 65535
    if not tile or long_first:
        tile = default_tile(nq, h, batch, d, causal)
    if tile not in (1, 2, 3) or (tile == 3 and d != 64):
        raise ValueError("invalid MXFP8 inference tile")
    m = 128 if tile == 2 else 64
    warps = m * d // 2048
    stages = 3 if tile == 3 else 2
    tiles = triton.cdiv(nq, m)
    grid = (h, batch, tiles) if long_first else (tiles, h, batch)
    packed_forward[grid](
        q, None, kd, ks, None, out, None, None, cu_q, cu_k, k_desc, None,
        h, g, d, scale, m, 64, vd, vs, v_desc, CAUSAL=causal,
        LSE=lse, LONG_FIRST=long_first, STAT_STRIDE=q.shape[0] if lse is not None and cu_q is not None else None,
        DENSE_Q=nq, DENSE_K=nk, QB=qb, QT=qt, QH=qh, num_warps=warps, num_stages=stages,
    )
    return out


# TMA descriptors depend on the real CUDA pointers. They cannot be constructed
# in a fake tensor implementation or reconstructed from tensor metadata alone.
@torch.library.custom_op("rtx::flash_attention_mxfp8_inference", mutates_args=(), device_types="cuda")
def forward(q: Tensor, k: Tensor, v: Tensor, cu_q: Tensor | None, cu_k: Tensor | None,
            nq: int, nk: int, causal: bool, scale: float, tile: int = 0, left: int = -1, right: int = -1) -> Tensor:
    _check_arch(q.device)
    if not q.numel() or not k.numel():
        return q.new_zeros(q.shape)
    if max(q.numel(), k.numel()) >= 2**31:
        raise ValueError("MXFP8 attention needs fewer than 2**31 elements per operand")
    with torch.cuda.device(q.device):
        q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
        return _launch(q, k, v, cu_q, cu_k, nq, nk, causal, scale, tile=tile, window=(left, right))


@forward.register_fake
def _fake(q, k, v, cu_q, cu_k, nq, nk, causal, scale, tile=0, left=-1, right=-1):
    return q.new_empty(q.shape)
