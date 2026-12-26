"""Fold the E32 row restoration factors into stochastic gradient rounding.

The gate/up partner launch already knows both scalar factors and has four
threads for each row. One contiguous prefix of the scale CTAs writes the
restoration vector. There is no read of a peer CTA's output. Both consumers
launch after this grid. No route, contraction or Philox index is reordered.
"""

import operator
from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch import Tensor

from rtx.experimental_situ_eden import _check_buffers
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_partner_tile import PartnerTile

from . import situ_partner_rng as rng


@dataclass(frozen=True)
class Restore(PartnerTile):
    order: int = 0

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.order == 1):
            count = m * k // (64 * self.cols)
            block = (block + self.grad.extra + self.partner.extra) % (
                count + self.grad.extra + self.partner.extra
            )
        elif cutlass.const_expr(self.order > 1):
            # Start independent transpose CTAs before the scale work. The
            # prefix exchanges two disjoint ranges of whole CTAs.
            first = self.grad.extra + self.partner.extra
            chunk = self.order - 2
            count = self.partner.segment * 32 * 512 // (64 * self.cols)
            pivot = count if cutlass.const_expr(chunk == 0) else count // chunk
            if block < pivot:
                block = block + first
            elif block < pivot + first:
                block = block - pivot
        if block < self.grad.extra:
            if tid < 128:
                tmp, maximum, key, dst, f, r, factors = args[-7:]
                idx = block * 128 + tid
                scale = self.grad.rounder.tensor_scale(maximum)
                if idx < m:
                    numerator = scale * f[0]
                    # Match div.full from the compiled Inductor restoration.
                    factors[idx] = nvvm.inline_ptx_hl(
                        "div.full.f32 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Float32],
                        read_only_args=[numerator, r[idx]],
                    )
                self.grad.round4(tmp, scale, key, dst, idx)
        elif block < self.grad.extra + self.partner.extra:
            if tid < 128:
                self.partner.finish_scales(args, block - self.grad.extra)
        else:
            self.transpose(x, args, m, k, block - self.partner.extra - self.grad.extra)


@torch.library.custom_op("rtx_study::e32_restore", mutates_args=(), device_types="cuda")
def restore(
    w: list[Tensor],
    x: list[Tensor],
    index: int,
    start: int,
    other: int,
    r: Tensor,
    mode: str,
) -> list[Tensor]:
    layout, order = mode.split("_")
    if (
        layout not in ("n", "w", "v")
        or order not in ("0", "1", "2", "4", "6", "10")
        or len(w) != 7
        or len(x) != 4
    ):
        raise ValueError("Expected E32 gate operands")
    q = w[0]
    key = rng.check_key(w[6], index, q.device)
    a, m, k, args, out = rng.join(w, key, start, 32, "partner_z")
    if (
        m not in (16384, 32768)
        or k != 512
        or w[4].shape[0] != 8192
        or start < 512
        or other < 512
        or q.data_ptr() % 8
    ):
        raise ValueError("Expected aligned D512 E32 H128")
    tmp, peak, keys, f = x
    scalar = ((1,), torch.float32)
    _check_buffers(
        q.device,
        [tmp, peak, f, r],
        [((m, 16), torch.bfloat16), scalar, scalar, ((m,), torch.float32)],
    )
    if tmp.data_ptr() % 8 or keys.data_ptr() != w[6].data_ptr():
        raise ValueError("Expected one RNG and aligned BF16 scales")
    op = Restore(
        a,
        rng.Inline(tmp, other),
        32 if layout == "n" else 64,
        256 if layout == "v" else 128,
        0,
        int(order),
    )
    assert op.grad.extra * 128 >= m
    sx = out[2].new_empty(tmp.shape)
    factors = torch.empty_like(r)
    launch(op, m, k, *args, tmp, peak, key, sx, f, r, factors)
    return [*out, sx, factors]


@restore.register_fake
def fake(w, x, index, start, other, r, mode):
    return [
        *rng.fake(w, x, index, start, other, True, "64x32x128", 32)[:5],
        torch.empty_like(r),
    ]


def rewrite(graph, mode):
    ns = torch.ops.rtx_study
    (joined,) = graph.find_nodes(op="call_function", target=ns.e32_joined.default)
    div = joined.args[0][4]
    mul, r = div.args
    lo, hi = mul.args
    factor = lo.args[0]
    partner, i = factor.args
    assert (
        partner.target == ns.partner_seed.default
        and i == 5
        and factor.target == operator.getitem
    )
    assert (
        div.target == torch.ops.aten.div.Tensor
        and mul.target == torch.ops.aten.mul.Tensor
    )
    assert (
        lo.target == hi.target == torch.ops.aten.select.int
        and lo.args == (factor, 0, 0)
        and hi.args == (factor, 0, 1)
    )
    assert all(not n.kwargs for n in (partner, div, mul, lo, hi))
    w, x, index, start, other, gate, tile, e = partner.args
    assert gate and e == 32 and tile in ("64x32x128", "64x64x256") and x[2] is w[6]
    assert (
        len(partner.users) == 6
        and len(div.users) == len(mul.users) == 1
        and len(factor.users) == 2
    )
    with graph.inserting_before(partner):
        new = graph.call_function(
            ns.e32_restore.default, (w, x, index, start, other, r, mode)
        )
        new.meta["val"] = [*partner.meta["val"][:5], div.meta["val"]]
    partner.replace_all_uses_with(new)
    factor.meta["val"] = div.meta["val"]
    div.replace_all_uses_with(factor)
    for n in (div, mul, lo, hi, partner):
        graph.erase_node(n)
    graph.lint()


@dataclass(frozen=True)
class StartZ(PartnerTile):
    """Start the 64-row hidden transpose before either scale grid."""

    order: int = 1

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        count = m * k // (64 * self.cols)
        total = count + self.grad.extra + self.partner.extra
        block = (block + total - count // self.order) % total
        if block < self.grad.extra:
            if tid < 128:
                tmp, maximum, uniforms, dst, factors, f = args[-6:]
                idx = block * 128 + tid
                scale = self.grad.rounder.tensor_scale(maximum)
                if idx == 0:
                    factors[0] = scale
                    factors[1] = f[0]
                self.scatter_scales(tmp, scale, uniforms, dst, idx, args[-7])
        elif block < self.grad.extra + self.partner.extra:
            if tid < 128:
                self.partner.finish_scales(args, block - self.grad.extra)
        else:
            self.transpose(x, args, m, k, block - self.partner.extra - self.grad.extra)
