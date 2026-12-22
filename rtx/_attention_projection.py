"""Projection dispatch shared by functional, module and prepared attention."""

from dataclasses import replace
from functools import lru_cache

import torch
from torch.nn import functional as F

# The low six bits are the original immutable panel ID. Only that part
# crosses into attention autograd. Zero in every upper field is the old seed.
PANEL_STRIDE = 64
# Preserve every existing panel and QKV ID in the low seventeen bits.
CORE_STRIDE = PANEL_STRIDE * 2048
BACKWARD_STRIDE = 32
FWD = (
    "pingpong_n",
    "packed_scales",
    "pingpong_m",
    "interleaved",
    "pingpong_n2",
    "tall_grid",
    "deep_grid",
    "single_stage",
    "packed_four_warps",
)
BWD = ("pingpong_n", "interleaved", "pingpong_m", "pingpong_n2", "single_stage")
DW = (*BWD, "split2", "split4", "split8")


def split_parts(code):
    return (0, 0, 0, 0, 0, 2, 4, 8)[(code // 128) % 8]


def split_fits(code, panel, weights, scratch_bytes, capacity=0):
    from ._qk_mxfp8_schedule import PLANS

    parts = split_parts(code)
    if not parts:
        return True
    # Do not spend the same allowance twice. Count all three partials even
    # for sequential or tied QKV. A combined weight has the same total size.
    if not weights or PLANS[panel].partial_kv:
        return False
    if PLANS[panel].restore_o:
        if capacity <= 0:
            return False
        scratch_bytes -= 2 * capacity * weights[0].size(0)
    return 4 * parts * sum(w.numel() for w in weights) <= scratch_bytes


def valid_schedule(code, training):
    return (
        type(code) is int
        and 0 <= code < 2048
        and code % 16 < len(FWD)
        and (code // 16) % 8 < len(BWD)
        and (training or code < 16)
    )


def describe(code):
    return (
        FWD[code % 16],
        BWD[(code // 16) % 8],
        DW[(code // 128) % 8],
        "quad" if code // 1024 else "vector_quad",
    )


@lru_cache(maxsize=128)
def _configs(code):
    from .autotune.pingpong import forward_choices
    from .fp8 import DEFAULT_MXFP8_PREQUANT_CONFIG as base
    from .fp8_bwd import DEFAULT_MXFP8_BWD_CONFIG as grad

    n, m, n2 = tuple(forward_choices(base))
    fwd, dx, dw, pack = describe(code)
    forward = n
    if fwd in ("packed_scales", "packed_four_warps"):
        quant = replace(
            n.quant,
            quant_store_bits=32,
            load_bits=64,
            native_scale_store="packed",
            num_warps=4 if fwd == "packed_four_warps" else 8,
        )
        forward = replace(n, quant=quant)
    elif fwd in ("tall_grid", "deep_grid"):
        # Smaller CTA tiles need the row-major scale producer. Keep FP32
        # quantization and infinity rounding unchanged on both operands.
        gemm = replace(
            base.gemm,
            tile_m=64,
            atom_layout_m=2,
            scale_role="producer",
            scale_layout="row_major",
            stages=3 if fwd == "deep_grid" else 2,
        )
        forward = replace(
            base, gemm=gemm, quant=replace(base.quant, scale_layout="row_major")
        )
    else:
        forward = {
            "pingpong_n": n,
            "pingpong_m": m,
            "pingpong_n2": n2,
            "interleaved": base,
            "single_stage": replace(base, gemm=replace(base.gemm, stages=1)),
        }[fwd]

    def leg(which, name):
        gemm = {
            "pingpong_n": n.gemm,
            "pingpong_m": m.gemm,
            "pingpong_n2": n2.gemm,
            "interleaved": which.gemm,
            "single_stage": replace(which.gemm, stages=1),
        }[name]
        return replace(which, gemm=gemm)

    return forward, replace(
        grad,
        dx=leg(grad.dx, dx),
        dw=grad.dw if split_parts(code) else leg(grad.dw, dw),
        quant_schedule=pack,
    )


@lru_cache(maxsize=512)
def _projection_options(m, n, k, code=0):
    from .fp8 import _intern_prequant_config
    from .fp8_bwd import _intern_bwd_config
    from .kernels.mxfp8 import MXFP8Problem

    problem = MXFP8Problem(m, n, k)
    forward, grad = _configs(code)
    if parts := split_parts(code):
        from ._mlp_schedules import split_weight_gradient

        if m < parts * 4 * grad.dw.gemm.tile_k:
            return None, None
        grad = split_weight_gradient(grad, m, parts)
    if forward.rejection(problem) or grad.implementation_rejection(problem):
        return None, None
    return _intern_prequant_config(forward), _intern_bwd_config(grad)


@torch.compiler.assume_constant_result
def _keys(m, n, k, code):
    # A compatible attention bucket may be replayed with different row
    # counts. Always recheck the exact static shape at specialization time.
    options = _projection_options(m, n, k, code)
    if code and options[0] is None:
        return _projection_options(m, n, k)
    return options


def project(x, weight, precision, code=0):
    if precision == "bf16":
        return F.linear(x, weight)
    from .fp8 import _run_prequant, mxfp8_linear
    from .fp8_bwd import _mxfp8_linear_train_op

    forward, grad = _keys(x.size(0), weight.size(0), x.size(-1), code)
    if forward is None:
        return mxfp8_linear(x, weight, autotune="off")
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return _mxfp8_linear_train_op(x, weight, forward, grad)
    return _run_prequant(x, weight, forward)
