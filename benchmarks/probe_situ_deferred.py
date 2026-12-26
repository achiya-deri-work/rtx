"""Exact forward-only square layout and deferred transpose for SiTU H128."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import _alloc
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_square_weights import ForwardSquareWeights, SquareWeights


@dataclass(frozen=True)
class Transpose(SquareWeights):
    @cute.kernel
    def kernel(self, x, args):
        sf, backward, sb = args
        lane = cute.arch.lane_idx()
        k = self.width
        m = self.rows
        tid = cute.arch.thread_idx()[0]
        wid = tid // 32
        block = cute.arch.block_idx()[0]
        r0 = block // (k // 64) * 64
        c0 = block % (k // 64) * 64

        rows = x.shape[0] * 2 // k
        alloc = cutlass.memory.SmemAllocator()
        space = alloc.allocate_tensor(
            Uint32, cute.make_layout((2, 16, 32), stride=(512, 32, 1))
        )
        sc = alloc.allocate_tensor(Uint32, cute.make_layout(16))
        local = tid // 8
        chunk = tid % 8
        part = chunk // 2
        loc = (local % 16 + chunk % 2 * 16) ^ (part * 4)

        rf = self.forward_row(r0 + local, rows)
        word = nvvm.inline_ptx_hl(
            "ld.global.u32 {$w0}, [{$r0}];",
            write_only_types=[Uint32],
            read_only_args=[x.iterator + (rf * k + c0) // 2 + chunk * 4],
        )
        space[0, local // 16 * 4 + part, loc] = word
        if tid < 16:
            sr = self.forward_row(r0 + tid // 4 * 16, rows)
            sc[tid] = Uint32(sf[self.scale_offset(sr * k + c0 + tid % 4 * 16, k)])
        cute.arch.sync_threads()
        word = space[0, wid, lane ^ ((wid % 4) * 4)]
        packed = Uint32(word)
        for j in cutlass.range_constexpr(3):
            distance = 1 << j
            mask = Uint32(0x0F0F0F0F)
            if cutlass.const_expr(j == 1):
                mask = Uint32(0x00FF00FF)
            if cutlass.const_expr(j == 2):
                mask = Uint32(0x0000FFFF)
            other = cute.arch.shuffle_sync_bfly(packed, distance)
            if lane & distance:
                packed = (packed & ~mask) | ((other >> (distance * 4)) & mask)
            else:
                packed = (packed & mask) | ((other & mask) << (distance * 4))

        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        space[1, wid, bw ^ ((wid // 4) * 4)] = packed
        cute.arch.sync_threads()
        b = space[1, part * 4 + local // 16, loc]
        dest2 = self.backward_row(r0, c0 + local, rows) * m + r0 % m + chunk * 8
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[backward.iterator + dest2 // 2, b],
        )
        if tid < 64:
            h = Uint32(0)
            for j in cutlass.range_constexpr(4):
                h |= sc[j * 4 + tid // 16] << (j * 8)
            of = self.backward_row(r0, c0 + tid, rows) * m + r0 % m
            st = of // 16
            if cutlass.const_expr(self.native):
                st = self.scale_offset(of, m)
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};", read_only_args=[sb.iterator + st, h]
            )


@torch.library.custom_op("rtx_study::h128_single", mutates_args=(), device_types="cuda")
def single(
    x: torch.Tensor,
    outer: torch.Tensor,
    experts: int,
    gate: bool,
    panel: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    assert (
        m % (128 * experts) == k % 128 == 0
        and height in (16, 32, 64)
        and x.data_ptr() % 16 == 0
    )
    out = single_fake(x, outer, experts, gate, panel, height)
    launch(
        ForwardSquareWeights(m // experts, k, gate, True, panel, height),
        m,
        k,
        x,
        outer,
        *out,
    )
    return out


@single.register_fake
def single_fake(x, outer, experts, gate, panel, height):
    return tuple(_alloc(x, *x.shape))


@torch.library.custom_op(
    "rtx_study::h128_transpose", mutates_args=(), device_types="cuda"
)
def transpose(
    x: torch.Tensor,
    sf: torch.Tensor,
    experts: int,
    gate: bool,
    panel: int,
    dy: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape[0], x.shape[1] * 2
    assert m % (128 * experts) == k % 128 == 0
    # Optional ordering edge. AOTAutograd otherwise hoists the transpose
    # onto the forward side. No upstream gradient bytes are read.
    if dy is not None:
        assert dy.shape[-1] == (k if gate else m // experts)
    out = transpose_fake(x, sf, experts, gate, panel, dy)
    launch(Transpose(m // experts, k, gate, True, panel), m, k, x, sf, *out)
    return out


@transpose.register_fake
def transpose_fake(x, sf, experts, gate, panel, dy=None):
    return tuple(_alloc(x, experts * x.shape[1] * 2, x.shape[0] // experts))


def deferred(x, outer, experts, gate, native, panel, height):
    assert native
    q, s = single(x, outer, experts, gate, panel, height)
    return q, s, q, s
