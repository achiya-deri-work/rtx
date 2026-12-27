"""H128 expert dW operand packing with sixteen input values per lane."""

from dataclasses import dataclass

import cutlass
from cutlass import Float8E4M3FN, Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import JointPartners
from .situ_square_weights import ReusePack


class _Transpose64:
    @cute.jit
    def _transpose64(
        self, x, args, m, k, block, scratch, first: cutlass.Constexpr = True
    ):
        if cutlass.const_expr(self.dense):
            if cutlass.const_expr(first):
                p = self.first
            else:
                p = self.second
        else:
            p = self.partner
        scales, outer, signs, q, s = args[:5]
        if cutlass.const_expr(p.static_width > 0):
            k = Int32(p.static_width)
        if cutlass.const_expr(p.reverse):
            block = m // 64 * (k // self.cols) - 1 - block
        row0 = block // (k // self.cols) * 64
        col0 = block % (k // self.cols) * self.cols
        tid = cute.arch.thread_idx()[0]
        for step in cutlass.range_constexpr(4 * self.cols // self.threads):
            pos = tid + step * self.threads
            row = pos // (self.cols // 16)
            col = (pos % (self.cols // 16)) * 16
            source = row0 + row
            if cutlass.const_expr(p.interleaved):
                # Read the physical gate/up pair, but apply signs and RHT
                # to the original, logically separate weight matrices.
                source = source % (m // 2) * 2 + source // (m // 2)
            if cutlass.const_expr(p.token_rows > 0):
                token = args[-7][source]
                source = token if (token >= 0) & (token < p.token_rows) else Int32(0)
            index = source * k + col0 + col
            factor = scales[p.scale_offset(index, k)].bitcast(Float8E4M3FN).to(Float32)
            if cutlass.const_expr(p.weight_z):
                factor *= Float32(0.0625) * args[10][row0 + row]
            else:
                factor *= outer[0]
            if signs[(row0 + row) % 128] < Float32(0.5):
                factor = -factor
            words = nvvm.inline_ptx_hl(
                "ld.global.v2.u32 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[Uint32, Uint32],
                read_only_args=[x.iterator + index // 2],
            )
            # Distribute rows across banks at the write, then spread
            # four independent 16-row groups over banks at the read.
            mask = (row % (512 // self.cols)) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
            for j in cutlass.range_constexpr(8):
                a, b = p._decode_native_pair(Int32(words[j // 4] >> (8 * (j % 4))))
                scratch[row * self.cols + ((col + 2 * j) ^ mask)] = a * factor
                scratch[row * self.cols + ((col + 2 * j + 1) ^ mask)] = b * factor
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(4 * self.cols // self.threads):
            pos = tid + step * self.threads
            col = pos // 4
            row = (pos % 4) * 16
            vals = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                mask = (
                    ((row + j) % (512 // self.cols))
                    ^ ((col // 32) * 8)
                    ^ ((row // 16) * 8)
                )
                vals[j] = scratch[(row + j) * self.cols + (col ^ mask)]
            p.wide_rotate(vals, signs, presigned=True)
            capacity = m if cutlass.const_expr(self.dense) else p.segment
            dest = (
                ((row0 // capacity) * k + col0 + col) * capacity + row0 % capacity + row
            )
            scale = p.wide_fit(vals, outer[0] * Float32(32), q, dest)
            s[p.scale_offset(dest, capacity)] = scale


@dataclass(frozen=True)
class PartnerTile(_Transpose64, ReusePack):
    """Each CTA transposes 64 expert slots. Four lanes write one output sector."""

    dense = False
    cols: int = 64
    threads: int = 128
    routes: int = 0

    def __post_init__(self):
        p = self.partner
        if (
            (self.cols, self.threads) not in ((32, 128), (64, 128), (64, 256))
            or p.mode != "partner_z"
            or p.rotation_size != 16
            or p.vpl != 16
            or p.segment <= 0
            or p.segment % 128
            or not p.signed_load
            or not 0 <= self.routes <= 8
            or (self.routes and not p.weight_z)
        ):
            raise ValueError("Expected a signed H128 dW partner with RHT16")

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        n = self.grad.extra + self.partner.extra + m * k // (64 * self.cols)
        self.kernel(x, args, m, k).launch(
            grid=(n, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        if block < self.grad.extra:
            if tid < 128:
                tmp, maximum, uniforms, dst, factors, f = args[-6:]
                idx = block * 128 + tid
                scale = self.grad.rounder.tensor_scale(maximum)
                if idx == 0:
                    factors[0] = scale
                    factors[1] = f[0]
                if cutlass.const_expr(self.routes > 0):
                    self.scatter_scales(tmp, scale, uniforms, dst, idx, args[-7])
                else:
                    self.grad.round4(tmp, scale, uniforms, dst, idx)
        elif block < self.grad.extra + self.partner.extra:
            if tid < 128:
                self.partner.finish_scales(args, block - self.grad.extra)
        else:
            self.transpose(x, args, m, k, block - self.partner.extra - self.grad.extra)

    @cute.jit
    def scatter_scales(self, tmp, scale, uniforms, dst, idx, inverse):
        # Route copies share exactly the same stochastic rounding draw.
        groups = self.grad.rounder.groups
        for i in cutlass.range(
            idx * 4, self.grad.rounder.rows * groups, self.grad.extra * 512, unroll=1
        ):
            row, col = i // groups, i % groups
            word = self.grad.round_word(tmp, scale, uniforms, i)
            for rank in cutlass.range_constexpr(self.routes):
                raw = inverse[row * self.routes + rank]
                if (raw >= 0) & (raw < inverse.shape[0]):
                    offset = self.grad.scale_offset(
                        (Int32(raw) * groups + col) * 16, groups * 16
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[dst.iterator + offset, word],
                    )

    @cute.jit
    def transpose(self, x, args, m, k, block):
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(64 * self.cols)
        )
        self._transpose64(x, args, m, k, block, scratch)


@dataclass(frozen=True)
class DenseJoint(_Transpose64, JointPartners):
    """Round two gradients and transpose both partners on one dense grid."""

    dense = True
    cols: int = 64
    threads: int = 256

    def __post_init__(self):
        if (self.cols, self.threads) not in ((32, 128), (64, 256), (64, 128)) or any(
            p.mode != "partner_z"
            or p.rotation_size != 16
            or p.segment
            or p.panel
            or p.weight_z
            or p.reverse
            or p.vpl != 16
            for p in (self.first, self.second)
        ):
            raise ValueError("Expected dense RHT16 partners with native scales")

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        tiles1 = self.m1 * self.k1 // (64 * self.cols)
        tiles2 = self.m2 * self.k2 // (64 * self.cols)
        blocks = self.first.extra + self.second.extra + tiles1 + tiles2
        self.kernel(x, args, tiles1).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, tiles1: cutlass.Constexpr):
        a, y, b = args[:10], args[10], args[11:]
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(64 * self.cols)
        )
        rounds = self.first.extra + self.second.extra
        if block < self.first.extra:
            if tid < 128:
                self.first.finish_scales(a, block)
        elif block < rounds:
            if tid < 128:
                self.second.finish_scales(b, block - self.first.extra)
        elif block < rounds + tiles1:
            self._transpose64(x, a, self.m1, self.k1, block - rounds, scratch, True)
        else:
            self._transpose64(
                y, b, self.m2, self.k2, block - rounds - tiles1, scratch, False
            )
