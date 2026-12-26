"""Experimental mixed CTA schedules for E32 dY. All stores are disjoint.

Row CTA: warp -> (one token, 128 channels) -> four slot payloads.
Each four-lane group sets one BF16 corrected scale in token order.
Column CTA: 64 slots x C -> C x 64. Each lane stores eight signed
BF16 pairs, then reads sixteen slots for one channel after the CTA
barrier. Each output lane owns eight bytes and one BF16 scale.
No CTA reads another CTA's output. The next kernel reduces the scales.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _parallel_dy_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_scatter_dy import ScatterRow
from rtx.kernels.situ_token_tile import TokenTile, round16


@dataclass(unsafe_hash=True)
class Mixed:
    capacity: int
    cols: int
    stripe: int
    burst: int

    def __post_init__(self):
        if (
            self.capacity not in (512, 1024)
            or self.cols not in (32, 64)
            or self.stripe not in (128, 256, 512)
        ):
            raise ValueError("Expected a balanced E32 D512 tile")
        self.blocks = self.capacity * 8 * self.stripe // (16 * self.cols)
        if self.burst <= 0 or self.blocks % self.burst:
            raise ValueError("Each stripe must contain complete groups")
        self.row = ScatterRow(512, 4, True)
        self.tile = TokenTile(512, self.capacity, self.cols, 4 * self.cols)

    @cute.jit
    def __call__(self, g, args, m: Int32, k: Int32, stream):
        self.kernel(g, args).launch(
            grid=(2 * self.blocks * (512 // self.stripe), 1, 1),
            block=(4 * self.cols, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, g, args):
        inv, index, signs, qr, tr, qc, tc = args
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        band = block // (2 * self.blocks) * self.stripe
        offset = block % (2 * self.blocks)
        rank = offset // (2 * self.burst) * self.burst + offset % self.burst
        if offset // self.burst % 2 == 0:
            pos = (rank * (4 * self.cols) + tid) * 4
            start = (pos // self.stripe) * 512 + band + pos % self.stripe
            loaded = nvvm.inline_ptx_hl(
                "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Float32] * 4,
                read_only_args=[g.iterator + start],
            )
            values = cute.make_rmem_tensor(4, Float32)
            for i in cutlass.range_constexpr(4):
                values[i] = BFloat16(loaded[i]).to(Float32)
            self.row.eden(values, inv, (qr, inv), tr, start, False)
        else:
            c = self.cols
            row0 = rank // (self.stripe // c) * 64
            col0 = band + rank % (self.stripe // c) * c
            row = tid // (c // 16)
            col = tid % (c // 16) * 16
            src = index[row0 + row] * 512 + col0 + col
            mask = Uint32(0)
            if signs[(row0 + row) % 128] < Float32(0.5):
                mask = Uint32(0x80008000)
            pairs = cute.make_rmem_tensor(8, Uint32)
            pairs.fill(mask)
            if (index[row0 + row] >= 0) & (index[row0 + row] < self.capacity * 8):
                round16(g, src, pairs, mask)
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Uint32, cute.make_layout(64 * c // 2)
            )
            swizzle = ((row // (64 // c)) % 8) ^ ((row // 16) * 4)
            for j in cutlass.range_constexpr(8):
                scratch[row * (c // 2) + ((col // 2 + j) ^ swizzle)] = pairs[j]
            cute.arch.sync_threads()
            axis = tid // 4
            slot = tid % 4 * 16
            vals = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                mask2 = (((slot + j) // (64 // c)) % 8) ^ ((slot // 16) * 4)
                bits = scratch[(slot + j) * (c // 2) + ((axis // 2) ^ mask2)]
                vals[j] = Float32(Uint16(bits >> ((axis % 2) * 16)).bitcast(BFloat16))
            cap = self.capacity
            dst = ((row0 // cap) * 512 + col0 + axis) * cap + row0 % cap + slot
            self.tile.wide_eden(vals, signs, qc, tc, dst, presigned=True)


def prepare(g, inv, index, signs, out, key):
    n, d = g.shape
    if not (
        n in (4096, 8192)
        and d == 512
        and g.dtype == torch.float32
        and g.data_ptr() % 32 == 0
        and inv.shape == (n, 4)
        and index.shape == (4 * n,)
        and signs.shape == (128,)
    ):
        raise ValueError("Expected aligned E32 dY with four routes")
    cols, stripe, burst = map(int, key.split("_"))
    launch(Mixed(n // 8, cols, stripe, burst), n, d, g, inv, index, signs, *out)


@torch.library.custom_op(
    "rtx_study::mixed_e32_dy", mutates_args=(), device_types="cuda"
)
def mixed(
    g: torch.Tensor,
    inv: torch.Tensor,
    index: torch.Tensor,
    signs: torch.Tensor,
    key: str,
) -> list[torch.Tensor]:
    if not all(
        x.is_contiguous() and x.device == g.device for x in (g, inv, index, signs)
    ) or (inv.dtype, index.dtype, signs.dtype) != (
        torch.int64,
        torch.int32,
        torch.float32,
    ):
        raise ValueError("Invalid E32 gather metadata")
    out = _parallel_dy_fake(g, inv, index, signs)
    prepare(g, inv, index, signs, out, key)
    return out


@mixed.register_fake
def fake(g, inv, index, signs, key):
    return _parallel_dy_fake(g, inv, index, signs)
