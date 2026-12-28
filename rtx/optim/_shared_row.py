"""Opt-in local equalization for the optimizer-owned D1024 H256 shared SiTU."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..experimental_situ_eden import (
    _aligned,
    _alloc,
    _check_buffers,
    _dual_gradient,
    _gradient_peaks,
    _join_spec,
    _paired_products,
    _partner_buffers,
)


@dataclass(frozen=True)
class RowPlan:
    # Only scheduling choices belong here. Scaling, draw streams and the
    # split-K reduction order must stay fixed across tuning candidates.
    chunks: int = 2
    gate_path: str = "pairs"
    evict_input: bool = True
    down_swizzle: int = 8
    rht128_threads: int = 256
    transpose_cols: int = 32


@torch.library.custom_op("rtx_experimental::situ_row_forward", mutates_args=(), device_types="cuda")
def _forward(
    x: Tensor, weights: list[Tensor], chunks: int, gate_path: str, evict: bool, swizzle: int
) -> list[Tensor]:
    from ..configs.nvfp4 import NVFP4Problem
    from ..configs.pingpong import pingpong_config
    from ..fp4 import _check_sm12x, _packed_fp4_view
    from ..kernels.mxfp8_saved import launch
    from ..kernels.nvfp4_gemm import compile_nvfp4_gemm
    from ..kernels.situ_eden import compile_fused
    from ..kernels.situ_shared import RowPack

    _check_sm12x(x.device)
    n = x.size(0)
    _aligned(n, 1024)
    if chunks < 1 or n % (128 * chunks) or gate_path not in ("pairs", "tma"):
        raise ValueError("Expected complete 128-row gate tiles per chunk")
    if swizzle not in (1, 2, 8):
        raise ValueError("Expected down swizzle 1, 2 or 8")
    fp8 = torch.float8_e4m3fn
    _check_buffers(
        x.device,
        [x, *weights],
        [
            ((n, 1024), torch.bfloat16),
            ((2,), torch.float32),
            ((512, 512), torch.uint8),
            ((512, 64), fp8),
            ((1024, 128), torch.uint8),
            ((1024, 16), fp8),
        ],
    )
    if x.data_ptr() % 16:
        x = x.clone()
    if any(w.data_ptr() % 16 for w in weights[1:]):
        raise ValueError("Expected aligned packed weights")
    out = _forward_fake(x, weights, chunks, gate_path, evict, swizzle)
    y, r, f, pre, q, s, z, sz = out
    outer, b, sb, v, sv = weights
    m = n // chunks
    gate = compile_fused(m, 512, 1024, "gate_" + gate_path + "_row", 16)
    down = compile_nvfp4_gemm(
        NVFP4Problem(m, 1024, 256),
        pingpong_config(fp4=True, tile_k=256, swizzle=swizzle),
        outer_factor_mode="pair",
    )
    for i in range(chunks):
        rows = slice(i * m, (i + 1) * m)
        launch(RowPack(evict), m, 1024, x[rows], outer, r[rows], f, q[rows], s[rows])
        gate(
            _packed_fp4_view(q[rows]),
            _packed_fp4_view(b),
            s[rows].view(m // 128, 8, 1024),
            sb.view(4, 8, 1024),
            pre[rows],
            (f[:2], r[rows], z[rows].view(-1), sz[rows].view(torch.uint8).view(-1)),
        )
        down(
            _packed_fp4_view(z[rows]),
            _packed_fp4_view(v),
            sz[rows].view(m // 128, 2, 1024),
            sv.view(8, 2, 1024),
            y[rows],
            f[2:],
        )
    return out


@_forward.register_fake
def _forward_fake(x, weights, chunks, gate_path, evict, swizzle):
    m = x.size(0)
    return [
        torch.empty_like(x),
        weights[0].new_empty(m),
        weights[0].new_empty(4),
        x.new_empty(m, 512),
        *_alloc(x, m, 1024),
        *_alloc(x, m, 256),
    ]


@torch.library.custom_op(
    "rtx_experimental::situ_row_partners", mutates_args=(), device_types="cuda"
)
def _partners(weight: list[Tensor], grad: list[Tensor], gate: bool, cols: int) -> list[Tensor]:
    """Make both partners after the adjoint arrives, including stochastic scale rounding."""
    from ..kernels.mxfp8_saved import launch
    from ..kernels.situ_eden import prepare
    from ..kernels.situ_shared import Repack, ScaleDraws
    from ..kernels.situ_square_weights import ReusePack

    q, s, f, sw, tmp, maximum, seed = grad
    m, d = q.size(0), q.size(1) * 2
    _aligned(m, d)
    if cols not in (32, 64) or len(weight) != 6 or (q.data_ptr() | tmp.data_ptr()) % 8:
        raise ValueError("Expected valid shared transpose tile and aligned operands")
    scalar = ((1,), torch.float32)
    _check_buffers(
        q.device,
        grad,
        [
            ((m, d // 2), torch.uint8),
            ((m, d // 16), torch.float8_e4m3fn),
            scalar,
            ((128,), torch.float32),
            ((weight[0].size(0), m // 16), torch.bfloat16),
            scalar,
            ((2,), torch.int32),
        ],
    )
    op, rows, k, params, out = _join_spec(
        *weight,
        seed,
        "partner_z_gu" if gate else "partner_down",
        16,
        16,
        True,
        1,
        None,
        0,
        False,
        128,
        seed_rounder=lambda op: ScaleDraws(op, 2 if gate else 1),
    )
    other = ScaleDraws(prepare("partner_z", *tmp.shape, pack_scales=True), 3 if gate else 0)
    saved = _alloc(q, d, m)
    launch(Repack(cols), m, d, q, s, f, sw, *saved)
    dst, factors = out[2].new_empty(tmp.shape), f.new_empty(2)
    # Repack uses the same unnormalized RHT128 outer as Prepare.partner_z.
    launch(ReusePack(op, other), rows, k, *params, tmp, maximum, seed, dst, factors, f * 32)
    return [*out, dst, factors, *saved]


@_partners.register_fake
def _partners_fake(weight, grad, gate, cols):
    q, s, f, sw, tmp, maximum, seed = grad
    out = _partner_buffers(*weight[:3], weight[4], 1, weight[0].size(0))
    return [*out, out[2].new_empty(tmp.shape), f.new_empty(2), *_alloc(q, q.size(1) * 2, q.size(0))]


def _project(plan, gate, grad, weight, saved, signs, seed, aux):
    qx, tx, qw, tw = grad
    sx, sw = signs
    mx, mw = _gradient_peaks(tx, tw).split(1)
    parts = 4 if gate else 8
    tile = f"128x128_split{parts}" if qx.size(0) % (128 * parts) == 0 else "64x128"
    xb, xsb, xsa, xf, wsa, wf, wb, wsb = _partners(
        [*weight, sx, tx, mx], [*saved, sw, tw, mw, seed], gate, plan.transpose_cols
    )
    if gate:
        xf = (xf[0] * xf[1]) / aux[0]
        aux = []
    return _paired_products(
        [qx, xb, xsa, xsb, xf, *aux],
        [qw, wb, wsa, wsb, wf],
        "row_restore" if gate else "wide_corrected",
        tile,
        False,
        False,
    )


class RowSiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, w, plan, outer, b, sb, v, sv):
        chunks = plan.chunks if x.size(0) % (128 * plan.chunks) == 0 else 1
        y, r, f, pre, q, s, z, sz = _forward(
            x, [outer, b, sb, v, sv], chunks, plan.gate_path, plan.evict_input, plan.down_swizzle
        )
        ctx.save_for_backward(r, pre, f, q, s, b, sb, v, sv, z, sz)
        ctx.plan = plan
        return y

    @staticmethod
    def backward(ctx, dy):
        r, pre, f, q, s, b, sb, v, sv, z, sz = ctx.saved_tensors
        signs = torch.rand(512, device=dy.device, dtype=torch.float32)
        seed = torch.randint(0, 2147483647, (2,), device=dy.device, dtype=torch.int32)
        sw, sx, sgx, sgw = signs.split(128)
        grad = _dual_gradient(dy.contiguous(), sx, sw, ctx.plan.rht128_threads)
        dd, *hidden = _project(
            ctx.plan,
            False,
            grad,
            (v, sv, f[3:]),
            (z, sz, f[2:3]),
            (sx, sw),
            seed,
            [r, pre, sgx, sgw],
        )
        dg, dx = _project(
            ctx.plan, True, hidden, (b, sb, f[1:2]), (q, s, f[:1]), (sgx, sgw), seed, [r]
        )
        return (dx, dg, dd) + (None,) * 6
