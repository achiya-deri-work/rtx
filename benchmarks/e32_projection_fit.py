"""One-pass projection experiments. All of them retain the direct NVFP4 forward."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from types import MethodType
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch._inductor import inductor_prims as prims

from rtx import experimental_direct_projection as direct
from rtx.experimental_dense_inductor import DenseScaleRounding
from rtx.experimental_situ_inductor import E32SiTUBackward
from rtx.fp8_bwd import _intern_bwd_config, _mxfp8_bwd_compiler_visible
from rtx.kernels import eden_direct, eden_dual_gradient

from . import masked_e32_gradients as study
from . import situ_angle
from .situ_draw_inputs import mark


@dataclass(frozen=True)
class Columns(eden_direct.RoundAxes):
    """Score each fixed E2M1 payload with its least-squares E4M3 scale."""

    @cute.jit
    def fit(self, t, h, divisor, outer):
        init = self._e4m3_scale(h / divisor)
        inv = Float32(1) / (init.to(Float32) * outer)
        dot = Float32(0)
        square = Float32(0)
        words = cute.make_rmem_tensor(2, Int32)
        for i in cutlass.range_constexpr(2):
            word = Int32(0)
            for j in cutlass.range_constexpr(4):
                p = i * 8 + j * 2
                a, b = t[p], t[p + 1]
                bits = Int32(self._quantize_pair(a * inv, b * inv))
                word |= (bits & 255) << (j * 8)
                u, v = self._decode_native_pair(bits)
                dot += a * u + b * v
                square += u * u + v * v
            words[i] = word
        scale = self._e4m3_scale(dot / (outer * cute.arch.fmax(Float32(0.25), square)))
        s = outer * scale.to(Float32)
        # Drop the identical ||t||^2 from the two squared errors.
        return (
            s * (Float32(2) * dot - s * square),
            scale.bitcast(Uint8),
            words[0],
            words[1],
        )

    @cute.jit
    def encode(self, t, q, s, at, width, outer):
        peak = Int32(0)
        for j in cutlass.range_constexpr(16):
            peak = cutlass.max(peak, t[j].bitcast(Int32) & 0x7FFFFFFF)
        h = peak.bitcast(Float32) / outer
        g, code, a, b = self.fit(t, h, Float32(6), outer)
        other, c, lo, hi = self.fit(t, h, Float32(4), outer)
        if other > g:
            code, a, b = c, lo, hi
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + at // 2, a, b],
        )
        s[self.scale_offset(at, width)] = code


@contextmanager
def specialize(key):
    # Applied only to direct projection sites during this process's capture.
    counts = Counter()
    original = eden_dual_gradient.DualGradient

    def make(*args, **kwargs):
        op = original(*args, **kwargs)
        if op.rotated:
            return op
        counts["dy"] += 1
        return situ_angle.Dual(op.partials, False, grid=(6.0, 4.0))

    def columns(rounding):
        counts["columns"] += 1
        return Columns(rounding)

    with ExitStack() as ctx:
        if key in ("fit", "dy"):
            ctx.enter_context(patch.object(eden_dual_gradient, "DualGradient", make))
        if key in ("fit", "columns"):
            ctx.enter_context(patch.object(eden_direct, "RoundAxes", columns))
        yield counts


class Hybrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, fwd, key):
        ctx.save_for_backward(x, w)
        ctx.key = key
        return direct._direct_forward(x, w, fwd)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        # Force Inductor to reserve the same entry in its batched seeds.
        # Rules removes the marker and draw before code generation.
        dy = mark(dy, torch.rand(1, device=dy.device, dtype=torch.float32))
        return *_mxfp8_bwd_compiler_visible(dy, x, w, ctx.key), None, None


def projection(self, x):
    y = Hybrid.apply(
        x.contiguous().flatten(0, 1), self.weight, self.plan[0], self.grad_key
    )
    return y.view(*x.shape[:-1], self.weight.shape[0])


def roles(key):
    if key == "attention":
        return ("qkv", "out")
    if key in ("qkv", "out"):
        return (key,)
    if key in ("nv", "dy", "columns", "fit"):
        return ()
    raise ValueError(key)


def build(a, key):
    model = study.job.build(a, key)
    assert key == "publish" and a.sample_sinkhorn
    for layer in model.layers:
        att = layer.self_attn
        assert not att.causal and att.qk_norm is not None
        for name in roles(a.policy):
            p = getattr(att, name + "_proj")
            _, b = study.mx_linear(a.tuning[name + "mx"], 8192, *p.weight.shape)
            p.grad_key = _intern_bwd_config(b)
            p.forward = MethodType(projection, p)
    return model


class Rules:
    def __init__(self):
        self.routed = E32SiTUBackward()
        self.dense = DenseScaleRounding()
        self.widths = Counter()

    def __call__(self, graph):
        self.routed(graph)
        self.dense(graph)
        for node in list(graph.nodes):
            if node.target != mark._opoverload:
                continue
            dy, rand = node.args
            assert rand.target == prims.random and len(rand.users) == 1
            lookup = rand.args[1]
            assert lookup.target == prims.lookup_seed and len(lookup.users) == 1
            seeds, index = lookup.args
            assert (
                seeds.target == prims.seeds and seeds.args[0] == 24 and 0 <= index < 24
            )
            (op,) = node.users
            assert op.target == torch.ops.rtx.mxfp8_linear_bwd_packed.default
            self.widths[dy.meta["val"].shape[-1]] += 1
            node.replace_all_uses_with(dy)
            for old in (node, rand, lookup):
                graph.erase_node(old)
        graph.lint()
