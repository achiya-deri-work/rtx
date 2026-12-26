"""Byte-decoder embedding adjoint with ordered FP32 accumulation."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import launch

from . import tail_fast_layers as layers


@dataclass(frozen=True)
class Ordered:
    width: int
    warps: int
    depth: int
    vocab: int = 257

    @cute.jit
    def __call__(self, grad, args, m: Int32, d: Int32, stream):
        self.kernel(grad, *args).launch(
            grid=(self.vocab * (self.width // (32 * self.warps)), 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, grad, indices, offsets, out):
        # Warp owns one token and 32 consecutive channels. Prefetch many
        # independent gathers before the strictly ordered accumulation.
        tid = cute.arch.thread_idx()[0] + cute.arch.block_idx()[0] * self.warps * 32
        token = tid // self.width
        col = tid % self.width
        start = offsets[token]
        stop = offsets[token + 1]
        acc = Float32(0)
        for i in cutlass.range(start, stop, self.depth, unroll=1):
            pos = cute.arch.lane_idx() + i
            idx = indices[cutlass.min(pos, stop - 1)]
            vals = cute.make_rmem_tensor(self.depth, Float32)
            for j in cutlass.range_constexpr(self.depth):
                row = cute.arch.shuffle_sync(idx, j)
                vals[j] = grad[row * self.width + col].to(Float32)
            for j in cutlass.range_constexpr(self.depth):
                v = Float32(0)
                if i + j < stop:
                    v = vals[j]
                acc = nvvm.inline_ptx_hl(
                    "add.rn.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Float32],
                    read_only_args=[acc, v],
                )
        out[tid] = BFloat16(acc)


@torch.library.custom_op(
    "rtx_experimental::byte_ordered_grad", mutates_args=(), device_types="cuda"
)
def ordered(
    dy: torch.Tensor, ids: torch.Tensor, warps: int, depth: int
) -> torch.Tensor:
    if (
        dy.shape[:-1] != ids.shape
        or dy.shape[-1] not in (512, 768, 1024)
        or dy.numel() >= 2**31
        or dy.dtype not in (torch.bfloat16, torch.float32)
        or ids.dtype != torch.int64
        or ids.device != dy.device
        or warps not in (1, 2, 4, 8)
        or depth not in (8, 16, 32)
    ):
        raise ValueError("Expected aligned byte decoder gradient")
    with torch.cuda.device(dy.device):
        keys, order = ids.reshape(-1).int().sort(stable=True)
        bounds = torch.searchsorted(
            keys, torch.arange(258, device=dy.device, dtype=torch.int32), out_int32=True
        )
        out = fake(dy, ids, warps, depth)
        launch(
            Ordered(dy.shape[-1], warps, depth),
            ids.numel(),
            dy.shape[-1],
            dy.contiguous(),
            order.int(),
            bounds,
            out,
        )
        return out


@ordered.register_fake
def fake(dy, ids, warps, depth):
    return dy.new_empty((257, dy.shape[-1]), dtype=torch.bfloat16)


class Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, w, warps, depth):
        ctx.save_for_backward(ids)
        ctx.warps, ctx.depth = warps, depth
        return torch.nn.functional.embedding(ids, w)

    @staticmethod
    def backward(ctx, dy):
        return None, ordered(dy, ctx.saved_tensors[0], ctx.warps, ctx.depth), None, None


class FloatLookup(Lookup):
    """Keep the FP32 producer boundary of Inductor's deterministic index_put."""

    @staticmethod
    def backward(ctx, dy):
        return (
            None,
            ordered(dy.float(), ctx.saved_tensors[0], ctx.warps, ctx.depth),
            None,
            None,
        )


@contextmanager
def deploy(warps=1, depth=32):
    prior = layers.backbone

    def install(*a, **kw):
        model = prior(*a, **kw)
        emb = model.embed_tokens
        if (
            emb.weight.shape != (257, 512)
            or model.lm_head.weight is not emb.weight
            or emb.padding_idx is not None
            or emb.sparse
            or emb.scale_grad_by_freq
            or emb.max_norm is not None
        ):
            raise ValueError("Expected unmodified tied byte embedding")
        emb.forward = lambda ids: Lookup.apply(ids, emb.weight, warps, depth)
        return model

    with patch.object(layers, "backbone", install):
        yield
