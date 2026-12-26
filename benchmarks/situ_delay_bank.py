"""Rebuild selected transposes from square packed rows inside E128 backward."""

from contextlib import nullcontext
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
import torch
from cutlass import Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx import experimental_situ_moe as moe
from rtx import experimental_situ_step as step
from rtx.experimental_situ_eden import _alloc, _check_buffers, _SiTU
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_published import PublishedGrid
from rtx.kernels.situ_square_weights import (
    ForwardSquareWeights,
    SquareWeights,
    StreamingSquareWeights,
)

from .probe_situ_deferred import transpose as legacy


class Single(ForwardSquareWeights):
    stream_input = True

    @cute.jit
    def pack_block(self, x, args, block):
        self.pack_forward_block(x, args[:3], block)


@dataclass(frozen=True)
class VectorTranspose(SquareWeights):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m * k // 4096, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        sf, out, sb = args
        k, m = self.width, self.rows
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        r0 = block // (k // 64) * 64
        c0 = block % (k // 64) * 64
        rows = x.shape[0] * 2 // k
        row = tid // 2
        rf = self.forward_row(r0 + row, rows)
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + (rf * k + c0) // 2 + tid % 2 * 16],
        )
        alloc = cutlass.memory.SmemAllocator()
        space = alloc.allocate_tensor(Uint32, cute.make_layout(512))
        sc = alloc.allocate_tensor(Uint32, cute.make_layout(16))
        if tid < 16:
            sr = self.forward_row(r0 + tid // 4 * 16, rows)
            sc[tid] = Uint32(sf[self.scale_offset(sr * k + c0 + tid % 4 * 16, k)])
        # Two lanes per input row. Each lane transposes four independent
        # 8x8 blocks in its 8-row group. The shared exchange joins 8 groups.
        for i in cutlass.range_constexpr(4):
            word = Uint32(words[i])
            for j in cutlass.range_constexpr(3):
                distance = 1 << j
                other = cute.arch.shuffle_sync_bfly(word, distance * 2)
                if cutlass.const_expr(j == 0):
                    mask = Uint32(0x0F0F0F0F)
                    if row & 1:
                        word = (word & ~mask) | ((other >> 4) & mask)
                    else:
                        word = (word & mask) | ((other & mask) << 4)
                else:
                    sel = Uint32(0x6240)
                    if cutlass.const_expr(j == 1):
                        if row & distance:
                            sel = Uint32(0x3715)
                    else:
                        sel = Uint32(0x5410)
                        if row & distance:
                            sel = Uint32(0x3276)
                    word = nvvm.inline_ptx_hl(
                        "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
                        write_only_types=[Uint32],
                        read_only_args=[word, other, sel],
                    )
            dest = tid % 2 * 32 + i * 8 + row % 8
            space[dest * 8 + (row // 8 ^ ((dest // 4 % 2) * 2 + dest // 32 * 4))] = word
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(4):
            dest = tid // 8 + j * 16
            val = space[dest * 8 + (tid % 8 ^ ((dest // 4 % 2) * 2 + dest // 32 * 4))]
            pos = self.backward_row(r0, c0 + dest, rows) * m + r0 % m
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[out.iterator + pos // 2 + tid % 8 * 4, val],
            )
        if tid < 64:
            h = Uint32(0)
            for j in cutlass.range_constexpr(4):
                h |= sc[j * 4 + tid // 16] << (8 * j)
            pos = self.backward_row(r0, c0 + tid, rows) * m + r0 % m
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[sb.iterator + self.scale_offset(pos, m), h],
            )


@torch.library.custom_op(
    "rtx_study::vector_bank_t", mutates_args=(), device_types="cuda"
)
def vector(
    x: torch.Tensor,
    sf: torch.Tensor,
    experts: int,
    gate: bool,
    panel: int,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape[0], x.shape[1] * 2
    assert experts == 128 and (m, k, panel) == (
        (32768, 768, 0) if gate else (98304, 128, 384)
    )
    _check_buffers(
        x.device,
        [x, sf],
        [((m, k // 2), torch.uint8), ((m, k // 16), torch.float8_e4m3fn)],
    )
    assert x.data_ptr() % 16 == 0
    assert dy.shape[-1] == (k if gate else m // experts)
    out = vector_fake(x, sf, experts, gate, panel, dy)
    launch(VectorTranspose(m // experts, k, gate, True, panel), m, k, x, sf, *out)
    return out


@vector.register_fake
def vector_fake(x, sf, experts, gate, panel, dy):
    return tuple(_alloc(x, experts * x.shape[1] * 2, x.shape[0] // experts))


@torch.library.custom_op(
    "rtx_study::partial_bank", mutates_args=(), device_types="cuda"
)
def partial(
    x: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    r: torch.Tensor,
    factors: torch.Tensor,
    inv: torch.Tensor,
    dx: int,
    panel: int,
    late: int,
) -> list[torch.Tensor]:
    e, d, h = down.shape
    n, k = inv.shape
    assert (e, d, h, n, k, dx, panel) == (128, 768, 128, 8192, 4, 0, 384)
    assert late in (1, 2, 3)
    _check_buffers(
        x.device,
        [x, gu, down, r, factors, inv],
        [
            ((n, d), torch.bfloat16),
            ((e, 256, d), torch.bfloat16),
            ((e, d, h), torch.bfloat16),
            ((n,), torch.float32),
            ((4,), torch.float32),
            ((n, k), torch.int64),
        ],
    )
    assert all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, gu, down, inv))
    out = partial_fake(x, gu, down, r, factors, inv, dx, panel, late)
    gate = (
        Single(256, d, True, True, dx, 64)
        if late & 1
        else StreamingSquareWeights(256, d, True, True, dx)
    )
    w = (
        Single(d, 128, False, True, panel, 64)
        if late & 2
        else StreamingSquareWeights(d, 128, False, True, panel)
    )
    launch(
        PublishedGrid(gate, w, WarpScatter(d, k), e * d // 32, True),
        n,
        d,
        x,
        gu,
        down,
        r,
        factors,
        factors[1:2],
        *out[:4],
        factors[3:],
        *out[4:8],
        inv,
        *out[8:],
    )
    return out


@partial.register_fake
def partial_fake(x, gu, down, r, factors, inv, dx, panel, late):
    out = step._published_grid_fake(x, gu, down, r, factors, inv, dx, panel, True)
    for i in (0, 1):
        if late & (1 << i):
            for j in (2, 3):
                out[i * 4 + j] = out[i * 4 + j].new_empty(0)
    return out


MODES = {"lateG": 1, "lateD": 2, "lateBoth": 3, "oldG": 1, "oldD": 2, "oldBoth": 3}


for prefix in ("dw", "td"):
    MODES.update({prefix + "G": 1, prefix + "D": 2, prefix + "Both": 3})


MODES.update(
    chainGA=3, chainGB=3, chainWA=3, chainWB=3, adjG=1, adjBoth=3, revG=1, revBoth=3
)


def build(grid, policy, plans, work, ref, opt):
    late = MODES[policy]
    original = policy.startswith("old")

    def transpose(*args):
        if original:
            return legacy(*args)
        return vector(*args)

    def prepare(x, gu, down, r, factors, inv, dx_panel, down_panel, reverse):
        assert reverse
        out = list(partial(x, gu, down, r, factors, inv, dx_panel, down_panel, late))
        if late & 1:
            out[2], out[3] = out[0].view_as(out[0]), out[1].view_as(out[1])
        if late & 2:
            out[6], out[7] = out[4].view_as(out[4]), out[5].view_as(out[5])
        return out

    class Saved:
        def __init__(self, ctx, dy):
            self.dx_panel = ctx.dx_panel
            self.experts = ctx.experts
            self.grouped = ctx.grouped
            self.hidden = ctx.hidden
            self.joint_peaks = ctx.joint_peaks
            self.needs_input_grad = ctx.needs_input_grad
            self.plan = ctx.plan
            self.reverse_x = ctx.reverse_x
            saved = list(ctx.saved_tensors)
            if late & 1:
                saved[5], saved[6] = transpose(
                    saved[5], saved[6], self.experts, True, self.dx_panel, dy
                )
            if late & 2:
                saved[8], saved[9] = transpose(
                    saved[8], saved[9], self.experts, False, self.plan.down_panel, dy
                )
            self.saved_tensors = tuple(saved)

    class Deferred(torch.autograd.Function):
        forward = staticmethod(_SiTU.forward)

        @staticmethod
        def backward(ctx, dy):
            return _SiTU.backward(Saved(ctx, dy), dy)

    scope = nullcontext()
    if policy.startswith(("dw", "td", "adj", "rev", "chain")):
        from torch._inductor import config

        from .situ_overlap_bank import Overlap

        base = config.post_grad_custom_pre_pass
        scope = config.patch(post_grad_custom_pre_pass=Overlap(base, late, policy))
    with (
        scope,
        patch.object(step, "_published_grid", prepare),
        patch.object(moe, "_SiTU", Deferred),
    ):
        result = grid.build(policy, plans, work, ref, opt, "registered")
    if policy.startswith(("dw", "td", "adj", "rev", "chain")):
        assert base.counts["dw_overlap"] == 1
    return result
