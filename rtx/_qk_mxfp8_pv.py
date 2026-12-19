"""Experimental packed SM120 MXFP8 value product."""

import torch
import triton
from torch import Tensor
from torch.library import custom_op, triton_op, wrap_triton
from triton.tools.tensor_descriptor import TensorDescriptor

from .attention import _check_arch
from .kernels.qk_mxfp8_packed import pack_square_pv_value, packed_forward


def _value_outputs(v):
    t, h, d = v.shape
    return v.new_empty(v.shape, dtype=torch.float8_e4m3fn), v.new_empty((t, h, d // 32), dtype=torch.uint8)


@triton_op("rtx::qk_mxfp8_pack_pv_value", mutates_args={})
def pack_mx_pv_value(v: Tensor, cu_k: Tensor, max_k: int) -> tuple[Tensor, Tensor]:
    """Encode each sequence-local 32-by-32 V patch once for PV and dP."""
    if (v.ndim != 3 or v.stride(2) != 1 or v.stride(1) != v.size(2)
            or v.stride(0) < v.size(1) * v.size(2)):
        raise ValueError("expected packed THD rows for V")
    data, scales = _value_outputs(v)
    if v.numel():
        _, heads, d = v.shape
        batch = cu_k.numel() - 1
        with torch.cuda.device(v.device.index):
            wrap_triton(pack_square_pv_value)[(triton.cdiv(max_k, 64), heads, batch)](
                v, data, scales, cu_k, heads, d, 64, v.stride(0), None, num_warps=4,
            )
    return data, scales


@pack_mx_pv_value.register_fake
def _pack_mx_pv_value_fake(v, cu_k, max_k):
    return _value_outputs(v)


def _forward_outputs(q, head_major, storage="bf16"):
    out = q.new_empty(q.shape, dtype=torch.uint8 if storage != "bf16" else torch.bfloat16)
    maximum = q.new_empty((q.shape[1], q.shape[0]) if head_major else q.shape[:-1], dtype=torch.float32)
    outputs = out, maximum, torch.empty_like(maximum)
    if storage != "bf16":
        outputs += (out.new_empty((*q.shape[:2], q.size(2) // 32)),)
    if storage == "mxfp8_residual":
        outputs += (out.new_empty((*q.shape[:2], q.size(2) // 2)),)
    return outputs


# The previous dispatcher name has cached Inductor graphs with fixed [T,H] outputs.
@custom_op("rtx::qk_mxfp8_pv_forward_stats", mutates_args=(), device_types="cuda")
def _mx_pv_forward_packed(
    q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor, vs: Tensor,
    cu_q: Tensor, cu_k: Tensor, max_q: int, scale: float, causal: bool = True, paired: bool = False, rows: int = 0, stages: int = 0,
    long_first: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    return _launch_pv(q, qs, k, ks, v, vs, cu_q, cu_k, max_q, scale, causal, paired, rows, stages, long_first, "bf16")


@custom_op("rtx::qk_mxfp8_pv_mx", mutates_args=(), device_types="cuda")
def _pv_mx(
    q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor, vs: Tensor,
    cu_q: Tensor, cu_k: Tensor, max_q: int, scale: float, causal: bool, paired: bool,
    rows: int, stages: int, long_first: bool, square: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _launch_pv(q, qs, k, ks, v, vs, cu_q, cu_k, max_q, scale, causal, paired, rows, stages, long_first,
                      "square" if square else "mxfp8")


@_pv_mx.register_fake
def _pv_mx_fake(q, qs, k, ks, v, vs, cu_q, cu_k, max_q, scale, causal, paired, rows, stages, long_first, square=False):
    return _forward_outputs(q, paired, "mxfp8")


@custom_op("rtx::qk_mxfp8_pv_residual", mutates_args=(), device_types="cuda")
def _pv_residual(
    q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor, vs: Tensor,
    cu_q: Tensor, cu_k: Tensor, max_q: int, scale: float, causal: bool, paired: bool,
    rows: int, stages: int, long_first: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _launch_pv(q, qs, k, ks, v, vs, cu_q, cu_k, max_q, scale, causal, paired, rows, stages, long_first, "mxfp8_residual")


@_pv_residual.register_fake
def _pv_residual_fake(q, qs, k, ks, v, vs, cu_q, cu_k, max_q, scale, causal, paired, rows, stages, long_first):
    return _forward_outputs(q, paired, "mxfp8_residual")


def _launch_pv(q, qs, k, ks, v, vs, cu_q, cu_k, max_q, scale, causal, paired, rows, stages, long_first, storage, *, gain_q=None, gain_k=None):
    _check_arch(q.device)
    q, k = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    v = v.view(torch.float8_e4m3fn)
    outputs = _forward_outputs(q, paired, storage)
    out, maximum, inv = outputs[:3]
    os = outputs[3] if storage != "bf16" else None
    corr = outputs[4] if storage == "mxfp8_residual" else None
    if storage in ("mxfp8", "square"):
        out = out.view(torch.float8_e4m3fn)
    if q.numel():
        _, heads, d = q.shape
        kv_heads = k.shape[1]
        k_desc = v_desc = None
        if k.numel() and k.data_ptr() % 16 == 0 and v.data_ptr() % 16 == 0:
            k_desc = TensorDescriptor.from_tensor(k.flatten(1), [64, d])
            v_desc = TensorDescriptor.from_tensor(v.flatten(1), [64, d])
        batch = cu_q.numel() - 1
        wide_query = (batch == 4 and max_q == 8192 and d == 128 and heads == kv_heads == 8
                      and q.shape == k.shape and q.size(0) == batch * max_q and k_desc is not None)
        if paired and d == 128 and max_q >= 1024 and k_desc is not None:
            # Reuse each K/V descriptor tile across twice as many query rows.
            m, warps = 128, 4
        else:
            m, warps = (128, 8) if wide_query else (64, 2 if paired and d == 64 else 4)
        if rows:
            if not paired or rows not in (64, 128):
                raise ValueError("invalid paired forward query tile")
            m, warps = rows, 2 if rows == d == 64 else 4
        if stages and (not paired or stages != 3 or d != 64 or m != 64):
            raise ValueError("three stages require a paired D64 M64 query tile")
        tiles = triton.cdiv(max_q, m)
        grid = (heads, batch, tiles) if long_first else (tiles, heads, batch)
        with torch.cuda.device(q.device.index):
            packed_forward[grid](
                q, qs, k, ks, None, out, maximum, inv, cu_q, cu_k, k_desc, None,
                heads, kv_heads, d, scale, m, 64, v, vs, v_desc, CAUSAL=causal,
                SQUARE_CODES=paired and d == 128, LONG_FIRST=long_first, GQ=gain_q, GK=gain_k,
                STAT_STRIDE=q.size(0) if paired else None, OS=os, CORR=corr, SQUARE_O=storage == "square",
                num_warps=warps, num_stages=(stages or 2) if k_desc is not None else 1,
            )
    return outputs


@_mx_pv_forward_packed.register_fake
def _mx_pv_forward_packed_fake(q, qs, k, ks, v, vs, cu_q, cu_k, max_q, scale, causal=True, paired=False, rows=0, stages=0, long_first=False):
    return _forward_outputs(q, paired)


def mx_pv_forward(q, qs, k, ks, v, cu_q, cu_k, max_q, max_k, scale, *, packed_v=None, causal=True, paired=False, rows=0, stages=0, long_first=False, output_storage="bf16"):
    """Run packed attention with FP32 stats and an MXFP8 value product."""
    if packed_v is None:
        packed_v = pack_mx_pv_value(v, cu_k, max_k)
    data, scales = packed_v
    if output_storage == "square":
        return _pv_mx(q, qs, k, ks, data.view(torch.uint8), scales, cu_q, cu_k, max_q, scale,
                      causal, paired, rows, stages, long_first, True)
    # Use the same byte-view dispatcher contract for all three MX payloads.
    op = {"bf16": _mx_pv_forward_packed, "mxfp8": _pv_mx, "mxfp8_residual": _pv_residual}[output_storage]
    return op(q, qs, k, ks, data.view(torch.uint8), scales, cu_q, cu_k, max_q, scale, causal, paired, rows, stages, long_first)
