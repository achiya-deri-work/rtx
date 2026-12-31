"""Explicit inference snapshots. No live parameters or implicit cache invalidation."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ._qk_mxfp8_projected import _project_output
from ._qk_mxfp8_pv import mx_pv_forward, pack_mx_pv_value
from ._qk_mxfp8_square import square_forward
from .attention import _check_arch, _window
from .kernels.qk_mxfp8_decode import cached_decode
from .kernels.qk_mxfp8_output import pack_output_weight, prepacked_output_linear
from .self_attention import _validate_pack, _validate_residual


@torch.library.custom_op("rtx::prepared_window_attention", mutates_args=(), device_types="cuda")
def _window_forward(q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor, vs: Tensor, cu: Tensor,
                    cu_k: Tensor | None, bound: int, left: int, right: int, packed: bool) -> list[Tensor]:
    from ._mxfp8_cute import _attention

    schedule = 9 if q.size(-1) == 64 and left + right >= 512 else 8
    out, _, _, *extra = _attention((q, qs, k, ks, v, vs, cu), bound, right == 0, 0, schedule, [],
                                  cu_k, packed, (left, right))
    return [out, *extra]


@_window_forward.register_fake
def _window_fake(q, qs, k, ks, v, vs, cu, cu_k, bound, left, right, packed):
    if packed:
        return [torch.empty_like(q), torch.empty_like(qs)]
    return [torch.empty_like(q, dtype=torch.bfloat16)]


@dataclass(frozen=True, eq=False)
class _Memory:
    owner: object
    kv: tuple[Tensor, Tensor, Tensor, Tensor]
    cu: Tensor
    bound: int


class _DecodeCache:
    def __init__(self, owner, kv, batch, length, capacity):
        self.owner = owner
        self._length = length
        self._next = min(length, capacity) % capacity
        self.cu = torch.arange(batch + 1, device=kv[0].device, dtype=torch.int32)
        self.kv = tuple(t.new_empty((batch, capacity, *t.shape[1:])) for t in kv)
        for buf, t in zip(self.kv, kv):
            buf[:, :length].copy_(t.unflatten(0, (batch, length))[:, -capacity:])

    @property
    def length(self):
        return self._length


class PreparedMXFP8Attention:
    """Frozen snapshot returned by MXFP8Attention.prepare_inference().

    Rebuild after changing weights. Each request owns its own decode cache.
    Keep the input device, precision and position conventions of the layer.
    """

    @torch.no_grad()
    def __init__(self, layer):
        q, k, v, o = (p.weight for p in (layer.q_proj, layer.k_proj, layer.v_proj, layer.out_proj))
        if layer.training:
            raise ValueError("call eval() before preparing inference")
        if not q.is_cuda or any(t.device != q.device or t.dtype != torch.bfloat16 for t in (q, k, v, o)):
            raise ValueError("expected BF16 projection weights on one CUDA device")
        _check_arch(q.device)
        self._owner = object()
        self._d, self._hq, self._hk = layer.head_dim, layer.num_heads, layer.num_kv_heads
        self._rope, self._eps = layer.rope, layer.eps
        self._causal, self._window = _window(layer.config.window_size, layer.causal)
        self._affine = None if layer.qk_weight is None else layer.qk_weight.clone()
        self._gain = None if layer.log_gain is None else layer.log_gain.flatten().clone()
        self._projection_precision = layer.config.projection_precision
        self._combined = layer.config.qkv_projection != "separate"
        if self._combined and layer.embed_dim == layer.kv_dim:
            self._qkv = torch.cat((q, k, v))
            self._q, self._kv = self._qkv.split((len(q), 2 * len(k)))
        else:
            self._qkv = None
            self._q = q.clone()
            self._kv = torch.cat((k, v))
        self._storage = layer.config.output_storage
        if self._storage == "mxfp8_square":
            self._storage = "square"
        if self._storage in ("mxfp8", "square"):
            self._out, self._scales = pack_output_weight(o)
        else:
            self._out, self._scales = o.clone(), None

    def _validate(self, x, sin, cos, cu, bound, weight):
        if x.ndim != 2 or x.size(1) != weight.size(1) or x.dtype != torch.bfloat16:
            raise ValueError("expected packed BF16 input with matching projection width")
        _validate_pack(x, sin, cos, cu, bound, self._d, self._hq, self._hk)
        if (sin is not None) != self._rope or (sin is not None and
                (sin.dtype != torch.float32 or cos.dtype != torch.float32)):
            raise ValueError("pass compact FP32 sin and cos exactly when rope=True")
        if any(t is not None and (t.device != weight.device or not t.is_contiguous())
               for t in (x, sin, cos, cu)):
            raise ValueError("expected contiguous inputs on the snapshot device")

    def _encode(self, x, sin, cos, cu, bound, query):
        gain = self._gain if query else None
        if self._affine is not None:
            if sin is None:
                sin = self._affine.new_zeros((len(x), self._d // 2))
                cos = torch.ones_like(sin)
            w = self._affine[0 if query else 1].expand(x.size(1), -1)
            data, scales, _ = square_forward(x, w, sin, cos, self._eps, gain, cu, bound)
        else:
            if sin is not None:
                lo, hi = x.float().chunk(2, dim=-1)
                c, s = cos[:, None], sin[:, None]
                x = torch.cat((lo * c - hi * s, hi * c + lo * s), -1)
            if gain is not None:
                x = x.float() * gain.exp()[None, :, None]
            data, scales = pack_mx_pv_value(x, cu, bound)
        return data.view(torch.uint8), scales

    def _linear(self, x, weight):
        from ._attention_projection import project
        return project(x, weight, self._projection_precision)

    def _project_kv(self, memory):
        if self._combined and memory.size(0) * self._kv.size(0) <= 2**31:
            return self._linear(memory, self._kv).chunk(2, -1)
        k, v = self._kv.chunk(2)
        return self._linear(memory, k), self._linear(memory, v)

    def _pack_kv(self, k, v, sin, cos, cu, bound):
        key = self._encode(k.unflatten(-1, (self._hk, self._d)), sin, cos, cu, bound, False)
        data, scales = pack_mx_pv_value(v.unflatten(-1, (self._hk, self._d)), cu, bound)
        return (*key, data.view(torch.uint8), scales)

    def _self(self, x, sin, cos, cu, bound):
        if self._kv.size(1) != x.size(1):
            raise ValueError("memory is required when kv_dim differs from embed_dim")
        if self._qkv is None or x.size(0) * self._qkv.size(0) > 2**31:
            q = self._linear(x, self._q)
            k, v = self._project_kv(x)
        else:
            h = self._hk * self._d
            q, k, v = self._linear(x, self._qkv).split((self._hq * self._d, h, h), -1)
        return (self._encode(q.unflatten(-1, (self._hq, self._d)), sin, cos, cu, bound, True),
                self._pack_kv(k, v, sin, cos, cu, bound))

    def _finish(self, out, extra, residual):
        if self._scales is not None:
            return prepacked_output_linear(out, extra[0], self._out, self._scales, residual)
        return _project_output(out, self._out, residual, *extra)

    def _attend(self, q, kv, cu, bound, cu_k, bound_k, residual):
        if self._window != (-1, -1):
            out, *extra = _window_forward(*q, *kv, cu, None if cu_k is cu else cu_k,
                                          bound, *self._window, self._storage == "mxfp8")
            return self._finish(out, extra, residual)
        k, ks, v, vs = kv
        result = mx_pv_forward(*q, k, ks, v, cu, cu_k, bound, bound_k, 1 / math.sqrt(self._d),
                               packed_v=(v, vs), paired=True, causal=self._causal,
                               output_storage=self._storage)
        return self._finish(result[0], result[3:], residual)

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def prepare_memory(self, memory, *, cu_seqlens, max_seqlen, sin=None, cos=None):
        """Project and encode a fixed packed memory once, including its offsets."""
        self._validate(memory, sin, cos, cu_seqlens, max_seqlen, self._kv)
        kv = self._pack_kv(*self._project_kv(memory), sin, cos, cu_seqlens, max_seqlen)
        return _Memory(self._owner, kv, cu_seqlens.clone(), max_seqlen)

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def __call__(self, x, memory=None, *, cu_seqlens, max_seqlen, sin=None, cos=None, residual=None):
        """Packed self-attention or cross-attention using prepare_memory() output."""
        cu, bound = cu_seqlens, max_seqlen
        self._validate(x, sin, cos, cu, bound, self._q)
        _validate_residual(x, residual)
        if memory is None:
            q, kv = self._self(x, sin, cos, cu, bound)
            return self._attend(q, kv, cu, bound, cu, bound, residual)
        if not isinstance(memory, _Memory) or memory.owner is not self._owner:
            raise ValueError("expected memory from this inference snapshot")
        if cu.shape != memory.cu.shape:
            raise ValueError("query and memory need the same number of sequence slots")
        q = self._linear(x, self._q).unflatten(-1, (self._hq, self._d))
        return self._attend(self._encode(q, sin, cos, cu, bound, True), memory.kv,
                            cu, bound, memory.cu, memory.bound, residual)

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def prefill(self, x, *, capacity, sin=None, cos=None):
        """Causal [batch, length, embed_dim] prefill. Return output and a mutable cache."""
        if not self._causal or x.ndim != 3 or not x.is_contiguous():
            raise ValueError("prefill requires a causal layer and contiguous [B,L,E] input")
        batch, length, _ = x.shape
        needed = min(length, self._window[0] + 1) if self._window[0] >= 0 else length
        if (type(capacity) is not int or not 1 <= length <= 8192 or not needed <= capacity <= 8192
                or not 1 <= batch <= 64):
            raise ValueError("expected B in [1,64], length in [1,8192] and capacity for the visible prefix")
        if any(t is not None and t.shape != (batch, length, self._d // 2) for t in (sin, cos)):
            raise ValueError("expected prefill position tables [B,L,D/2]")
        sin = None if sin is None else sin.flatten(0, 1)
        cos = None if cos is None else cos.flatten(0, 1)
        cu = torch.arange(batch + 1, device=self._q.device, dtype=torch.int32) * length
        flat = x.flatten(0, 1)
        self._validate(flat, sin, cos, cu, length, self._q)
        q, kv = self._self(flat, sin, cos, cu, length)
        y = self._attend(q, kv, cu, length, cu, length, None)
        if self._window[0] >= 0:
            capacity = min(capacity, self._window[0] + 1)
        return y.view_as(x), _DecodeCache(self._owner, kv, batch, length, capacity)

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def decode(self, x, cache, *, sin=None, cos=None):
        """Append one [B,E] input per sequence. The host cursor requires eager execution."""
        if not isinstance(cache, _DecodeCache) or cache.owner is not self._owner:
            raise ValueError("expected a decode cache from this inference snapshot")
        if torch.compiler.is_compiling():
            raise RuntimeError("decode uses an eager host cursor")
        with torch.cuda.device(self._q.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("decode uses an eager host cursor")
        batch, capacity = cache.kv[0].shape[:2]
        pos = cache.length
        if pos >= capacity and capacity != self._window[0] + 1:
            raise ValueError("decode cache at capacity")
        if x.ndim != 2 or x.size(0) != batch:
            raise ValueError("expected a decode token for every sequence")
        self._validate(x, sin, cos, cache.cu, 1, self._q)
        q, kv = self._self(x, sin, cos, cache.cu, 1)
        for buf, row in zip(cache.kv, kv):
            # RoPE has already encoded each absolute position. After wraparound,
            # the last W key/value pairs can be reduced in physical slot order.
            buf[:, cache._next].copy_(row)
        result = cached_decode(*q, *cache.kv, min(pos + 1, capacity), self._storage)
        y = self._finish(result[0], result[1:], None)
        cache._next = (cache._next + 1) % capacity
        cache._length = pos + 1
        return y
