"""Forward-only BF16 → MXFP8 attention → BF16 on SM120."""

import torch
import triton
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from .attention import _check_arch
from .kernels.attention_inference import pack_kv
from .kernels.qk_mxfp8_packed import packed_forward


def _operand(x):
    t = x.numel() // (x.shape[-2] * x.shape[-1])
    h, d = x.shape[-2:]
    return (x.new_empty((t, h, d), dtype=torch.float8_e4m3fn),
            x.new_empty((t, h, d // 32), dtype=torch.uint8))


def _strides(x):
    return (x.stride(0) if x.ndim == 4 else 0, x.stride(-3), x.stride(-2))


def _launch(q, k, v, cu_q, cu_k, nq, nk, causal, scale, *, lse=None):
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
    # Wider tiles reuse KV for twice as many queries. For small causal grids
    # keep more independent blocks and reduce work on the diagonal.
    narrow = nq < 128 or (causal and (nq * h * batch <= 32768 if d == 64 else nq < 4096))
    m = 64 if narrow else 128
    warps = m * d // 2048
    stages = 3 if narrow and d == 64 and causal else 2
    packed_forward[(triton.cdiv(nq, m), h, batch)](
        q, None, kd, ks, None, out, None, None, cu_q, cu_k, k_desc, None,
        h, g, d, scale, m, 64, vd, vs, v_desc, CAUSAL=causal,
        LSE=lse, STAT_STRIDE=q.shape[0] if lse is not None and cu_q is not None else None,
        DENSE_Q=nq, DENSE_K=nk, QB=qb, QT=qt, QH=qh, num_warps=warps, num_stages=stages,
    )
    return out


# TMA descriptors depend on the real CUDA pointers. They cannot be constructed
# in a fake tensor implementation or reconstructed from tensor metadata alone.
@torch.library.custom_op("rtx::flash_attention_mxfp8_inference", mutates_args=(), device_types="cuda")
def forward(q: Tensor, k: Tensor, v: Tensor, cu_q: Tensor | None, cu_k: Tensor | None,
            nq: int, nk: int, causal: bool, scale: float) -> Tensor:
    _check_arch(q.device)
    if not q.numel() or not k.numel():
        return q.new_zeros(q.shape)
    if max(q.numel(), k.numel()) >= 2**31:
        raise ValueError("MXFP8 attention needs fewer than 2**31 elements per operand")
    with torch.cuda.device(q.device):
        q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
        return _launch(q, k, v, cu_q, cu_k, nq, nk, causal, scale)


@forward.register_fake
def _fake(q, k, v, cu_q, cu_k, nq, nk, causal, scale):
    return q.new_empty(q.shape)
