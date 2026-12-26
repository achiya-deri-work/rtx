"""64-slot token-axis RHT16 and MS-EDEN for SiTU down dW."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import Codec


@cute.jit
def round16(x, offset, data, mask):
    """Recreate the scatter's BF16 boundary before applying signs."""
    for h in cutlass.range_constexpr(2):
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.f32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Float32] * 8,
            read_only_args=[x.iterator + offset + 8 * h],
        )
        for j in cutlass.range_constexpr(4):
            data[h * 4 + j] = mask ^ nvvm.inline_ptx_hl(
                "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[Uint32],
                read_only_args=[words[2 * j], words[2 * j + 1]],
            )


@dataclass(frozen=True)
class TokenTile(Codec):
    """Read a 16-channel slice per lane and exchange adjacent BF16 pairs.

    Invalid slots carry signed zeros just as in the 128-slot butterfly.
    Each group of four consecutive lanes emits 64 contiguous slot values
    for a single channel. Scratch is 8 KiB on the 64-channel packed path.
    """

    width: int
    capacity: int
    cols: int
    threads: int
    packed: bool = True
    wide: bool = True
    stripe: int = 0
    rotation_size = 16
    vpl = 16
    refine = True
    ptx_pairs = False

    def __post_init__(self):
        if (
            self.width <= 0
            or self.capacity <= 0
            or self.width % 128
            or self.capacity % 128
            or self.stripe < 0
            or self.width % (self.stripe or self.width)
            or (self.cols, self.threads) not in ((32, 128), (64, 256), (64, 128))
            or self.stripe % self.cols
        ):
            raise ValueError("Invalid RHT16 dY layout")

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m * self.width // (64 * self.cols), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args):
        signs, q, tmp, index = args
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        d = self.width
        row0 = block // (d // self.cols) * 64
        col0 = block % (d // self.cols) * self.cols
        if cutlass.const_expr(self.stripe > 0):
            # Visit the same channels across all routed copies of a token
            # before expanding the working set to the next stripe.
            tiles = self.stripe // self.cols
            pos = block // tiles
            row0 = (pos % (index.shape[0] // 64)) * 64
            col0 = (pos // (index.shape[0] // 64)) * self.stripe + (block % tiles) * self.cols
        stride = self.cols // 2 if cutlass.const_expr(self.packed) else self.cols
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout(64 * stride)
        )
        for step in cutlass.range_constexpr(4 * self.cols // self.threads):
            pos = tid + step * self.threads
            row = pos // (self.cols // 16)
            col = (pos % (self.cols // 16)) * 16
            token = index[row0 + row]
            mask = Uint32(0)
            if signs[(row0 + row) % 128] < Float32(0.5):
                mask = Uint32(0x80008000)
            data = cute.make_rmem_tensor(8, Uint32)
            data.fill(mask)
            if (token >= 0) & (token < x.shape[0] // d):
                offset = token * d + col0 + col
                if cutlass.const_expr(x.element_type == Float32):
                    round16(x, offset, data, mask)
                elif cutlass.const_expr(self.wide):
                    words = nvvm.inline_ptx_hl(
                        "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                        write_only_types=[Uint32] * 8,
                        read_only_args=[x.iterator + offset],
                    )
                    for j in cutlass.range_constexpr(8):
                        data[j] = words[j] ^ mask
                else:
                    for h in cutlass.range_constexpr(2):
                        words = nvvm.inline_ptx_hl(
                            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                            write_only_types=[Uint32] * 4,
                            read_only_args=[x.iterator + offset + h * 8],
                        )
                        for j in cutlass.range_constexpr(4):
                            data[h * 4 + j] = words[j] ^ mask
            for j in cutlass.range_constexpr(8):
                if cutlass.const_expr(self.packed):
                    swizzle = ((row // (64 // self.cols)) % 8) ^ ((row // 16) * 4)
                    scratch[row * stride + ((col // 2 + j) ^ swizzle)] = data[j]
                else:
                    swizzle = (
                        (row % (512 // self.cols))
                        ^ ((col // 32) * 8)
                        ^ ((row // 16) * 8)
                    )
                    scratch[row * stride + ((col + j * 2) ^ swizzle)] = data[j] << 16
                    scratch[row * stride + ((col + j * 2 + 1) ^ swizzle)] = data[
                        j
                    ] & Uint32(0xFFFF0000)
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(4 * self.cols // self.threads):
            pos = tid + step * self.threads
            col = pos // 4
            row = (pos % 4) * 16
            values = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                if cutlass.const_expr(self.packed):
                    swizzle = (((row + j) // (64 // self.cols)) % 8) ^ ((row // 16) * 4)
                    bits = scratch[(row + j) * stride + ((col // 2) ^ swizzle)]
                    values[j] = Float32(
                        Uint16(bits >> ((col % 2) * 16)).bitcast(BFloat16)
                    )
                else:
                    swizzle = (
                        ((row + j) % (512 // self.cols))
                        ^ ((col // 32) * 8)
                        ^ ((row // 16) * 8)
                    )
                    values[j] = scratch[(row + j) * stride + (col ^ swizzle)].bitcast(
                        Float32
                    )
            c = self.capacity
            start = ((row0 // c) * d + col0 + col) * c + row0 % c + row
            self.wide_eden(values, signs, q, tmp, start, presigned=True)
