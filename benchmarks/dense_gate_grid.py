"""D512 study of alternative NVFP4 scale choices for SiTU gate/up inputs.

One 16-element block spans lanes n and n+16. A lane selects its own eight
codes using a shared peak and combined squared loss. The existing packer's
CTA mapping, scale layout, interleaving, and backward ABI stay unchanged.
"""

import cutlass
import torch
from cutlass import Float8E4M3FN, Float32, Int32, Uint8, cute
from torch import Tensor

from rtx.kernels.situ_eden import Prepare

from . import dense_partner_source as base

eden = base.eden

# Entries are (peak divisor, signed offset in positive E4M3 codes).
GRIDS = {
    "native": ((6, 0), (4, 0)),
    "high": ((6.25, 0), (4.125, 0)),
    "low": ((5.75, 0), (3.875, 0)),
    "in": ((5.75, 0), (4.125, 0)),
    "out": ((6.25, 0), (3.875, 0)),
    "clip": ((6, 0), (4, 0), (6.5, 0)),
    "bracket": ((6.25, 0), (5.75, 0), (4.125, 0), (3.875, 0)),
    "between": ((6, 0), (4, 0), (5.5, 0)),
    "upper": ((6, 0), (4, 0), (6, 1), (4, 1)),
    "lower": ((6, 0), (4, 0), (6, -1), (4, -1)),
    "near": ((6, 0), (4, 0), (6, -1), (6, 1), (4, -1), (4, 1)),
}


class Grid(Prepare):
    def __init__(self, mode, aligned, grid):
        super().__init__(mode, aligned=aligned)
        self.choices = GRIDS[grid]
        self._compile_key = (*self._compile_key, self.choices)

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        best = Float32(0)
        code = Uint8(0)
        word = Int32(0)
        for j in cutlass.range_constexpr(len(self.choices)):
            divisor, offset = self.choices[j]
            scale = self._e4m3_scale(peak / (Float32(divisor) * outer))
            if cutlass.const_expr(offset != 0):
                raw = Int32(scale.bitcast(Uint8)) + offset
                scale = Uint8(cutlass.min(126, cutlass.max(8, raw))).bitcast(
                    Float8E4M3FN
                )
            loss, payload = self._candidate(values, scale.to(Float32) * outer, False)
            if cutlass.const_expr(j == 0):  # noqa: SIM114
                best, code, word = loss, scale.bitcast(Uint8), payload
            elif loss < best:
                best, code, word = loss, scale.bitcast(Uint8), payload
        return word, code


@torch.library.custom_op("rtx_study::gate_grid", mutates_args=(), device_types="cuda")
def pack(
    x: Tensor, f: Tensor, r: Tensor, weight: bool, grid: str
) -> tuple[Tensor, Tensor]:
    m, k = x.shape
    eden._check_sm12x(x.device)
    eden._aligned(m, k)
    if grid not in GRIDS or (weight and m % 256):
        raise ValueError("Invalid gate/up grid or partial 128-row pair")
    eden._check_buffers(
        x.device,
        [x, f, r],
        [((m, k), torch.bfloat16), ((1,), torch.float32), ((m,), torch.float32)],
    )
    q, s = eden._alloc(x, m, k)
    mode = "linear_gu_row" if weight else "linear_native_row"
    op = Grid(mode, x.data_ptr() % 16 == 0, grid)
    base.launch(op, m, k, x, f, q, s, r)
    return q, s


@pack.register_fake
def _fake(x, f, r, weight, grid):
    return eden._alloc(x, *x.shape)


def prepare(x, g, w):
    r, ones, factors = eden._peaks(x, g, w, 0.5, torch.compiler.is_compiling())
    return r, *ones.split((g.shape[0], w.shape[0])), factors


def gate(x, g, r, rg, factors, plan, xgrid, ggrid):
    fx, fg = factors[:2].split(1)
    a = (*pack(x, fx, r, False, xgrid), fx)
    b = (*pack(g, fg, rg, True, ggrid), fg)
    pre, q, s = eden._mm(a, b, plan.gate_warps, "gate_tma_row", r, factors=factors[:2])
    return a, b, pre, q, s


class _GridSiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan, xgrid, ggrid):
        r, rg, rd, factors = prepare(x, g, w)
        fx, fg, fz, fd = factors.split(1)
        a = (*pack(x, fx, r, False, xgrid), fx)
        b = (*pack(g, fg, rg, True, ggrid), fg)
        down = (*eden._prepare(w, [fd, rd], "linear_down_row"), fd)
        pre, q, s = eden._mm(
            a, b, plan.gate_warps, "gate_tma_row", r, factors=factors[:2]
        )
        z = (q, s, fz)
        out = eden._mm(
            z, down, plan.gate_warps, k128=plan.down_k128, factors=factors[2:]
        )
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.plan, ctx.dx_panel, ctx.experts, ctx.joint_peaks = plan, 0, 1, True
        ctx.save_for_backward(r, pre, *a, *b, *down, *z)
        return out[0]

    backward = staticmethod(eden._SiTU.backward)


def situ(x, g, w, schedule, xgrid, ggrid):
    flat, plan = eden._arguments(x, g, w, 0.5, 16, False, schedule)
    assert (
        plan.linear_pack
        and plan.joint_peaks
        and plan.gate_path == "tma"
        and plan.joint_dy
    )
    plan = eden._DenseRotationPlan(
        **{key: getattr(plan, key) for key in eden._DENSE_FIELDS}
    )
    return _GridSiTU.apply(flat, g, w, plan, xgrid, ggrid).view_as(x)
