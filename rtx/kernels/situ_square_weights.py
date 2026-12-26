"""Square NVFP4 weights for H128 SiTU training and inference snapshots."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import Codec, Prepare


@dataclass(frozen=True)
class SquareWeights(Codec):
    """A warp selects one 4/6 grid for a logical 16x16 weight tile.

    One lane owns eight consecutive nibbles. Transpose the two 8x8
    quadrants per half warp by exchanging one coordinate bit per step.
    Gate/up rows interleave only at the forward store.
    """

    stream_input = False
    # Separate compile-time stores so experiments can change L2 priority
    # for one orientation without duplicating the coordinate transforms.
    forward_store = backward_store = "st.global.u32 [{$r0}], {$r1};"
    forward_scale_store = backward_scale_store = forward_store

    rows: int
    width: int
    gate: bool
    native: bool
    panel: int = 0

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m * k // 4096, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        self.pack_block(x, args, cute.arch.block_idx()[0])

    @cute.jit
    def pack_sync(self):
        cute.arch.sync_threads()

    @cute.jit
    def pack_block(self, x, args, block):
        outer, forward, sf, backward, sb = args
        lane = cute.arch.lane_idx()
        k = self.width
        m = self.rows
        tid = cute.arch.thread_idx()[0]
        wid = tid // 32
        r0 = block // (k // 64) * 64
        c0 = block % (k // 64) * 64
        word, scale = self.encode_tile(x, outer, r0, c0, wid, lane)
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

        # A CTA covers 64 x 64 values. Each warp writes 32 words into
        # each layout. XOR the warp's tile column into the lane so a
        # reader can collect four adjacent 8-byte chunks in parallel.
        alloc = cutlass.memory.SmemAllocator()
        space = alloc.allocate_tensor(
            Uint32, cute.make_layout((2, 16, 32), stride=(512, 32, 1))
        )
        sc = alloc.allocate_tensor(Uint32, cute.make_layout(16))
        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        space[0, wid, lane ^ ((wid % 4) * 4)] = Uint32(word)
        space[1, wid, bw ^ ((wid // 4) * 4)] = packed
        if lane == 0:
            sc[wid] = Uint32(scale)
        self.pack_sync()

        # All scale and payload stores use the same logical row mapping.
        local = tid // 8
        chunk = tid % 8
        part = chunk // 2
        loc = (local % 16 + chunk % 2 * 16) ^ (part * 4)
        f = space[0, local // 16 * 4 + part, loc]
        b = space[1, part * 4 + local // 16, loc]
        rf = self.forward_row(r0 + local, x.shape[0] // k)
        dest = rf * k + c0 + chunk * 8
        nvvm.inline_ptx_hl(
            self.forward_store,
            read_only_args=[forward.iterator + dest // 2, f],
        )
        dest2 = (
            self.backward_row(r0, c0 + local, x.shape[0] // k) * m + r0 % m + chunk * 8
        )
        nvvm.inline_ptx_hl(
            self.backward_store,
            read_only_args=[backward.iterator + dest2 // 2, b],
        )
        if tid < 64:
            a = Uint32(0)
            h = Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sc[tid // 16 * 4 + j] << (j * 8)
                h |= sc[j * 4 + tid // 16] << (j * 8)
            at = self.scale_offset(
                self.forward_row(r0 + tid, x.shape[0] // k) * k + c0, k
            )
            nvvm.inline_ptx_hl(
                self.forward_scale_store, read_only_args=[sf.iterator + at, a]
            )
            of = self.backward_row(r0, c0 + tid, x.shape[0] // k) * m + r0 % m
            st = of // 16
            if cutlass.const_expr(self.native):
                st = self.scale_offset(of, m)
            nvvm.inline_ptx_hl(
                self.backward_scale_store, read_only_args=[sb.iterator + st, h]
            )

    @cute.jit
    def encode_tile(self, x, outer, r0, c0, wid, lane):
        k = self.width
        row0 = r0 + wid // 4 * 16
        col0 = c0 + wid % 4 * 16
        row = row0 + lane % 16
        col = col0 + lane // 16 * 8
        # Each BF16 word is dead after this load. The two packed outputs
        # have different lifetimes and keep the ordinary cache policy.
        inst = "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];"
        if cutlass.const_expr(self.stream_input):
            inst = (
                "{.reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0; "
                "ld.global.L2::cache_hint.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}], policy;}"
            )
        bits = nvvm.inline_ptx_hl(
            inst,
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + row * k + col],
        )
        v = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            v[2 * j] = Float32(Uint16(bits[j]).bitcast(BFloat16))
            v[2 * j + 1] = Float32(Uint16(bits[j] >> 16).bitcast(BFloat16))
        return self.encode46(v, outer[0], True)

    @cute.jit
    def forward_row(self, row, rows):
        m = self.rows
        if cutlass.const_expr(self.gate):
            row = row // m * m + row % (m // 2) * 2 + (row // (m // 2)) % 2
        elif cutlass.const_expr(self.panel > 0):
            # Group by output panel, then expert, without moving the transpose.
            local = row % m
            row = (
                local // self.panel * (rows // m) + row // m
            ) * self.panel + local % self.panel
        return row

    @cute.jit
    def backward_row(self, row, col, rows):
        if cutlass.const_expr(self.gate and self.panel > 0):
            return (
                col // self.panel * (rows // self.rows) + row // self.rows
            ) * self.panel + col % self.panel
        else:
            return row // self.rows * self.width + col


@dataclass(frozen=True)
class StreamingSquareWeights(SquareWeights):
    """Give the consumed BF16 weights low L2 replacement priority."""

    stream_input = True


@dataclass(frozen=True)
class ForwardSquareWeights(SquareWeights):
    """Encode a frozen bank with one 16x64 tile per four warps.

    Share the 16x16 grid choice and forward row permutation with training.
    The only exchange is for coalesced forward stores. Inference never
    consumes the transposed payload or the transposed scale layout.
    """

    height: int = 16

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m * k // (self.height * 64), 1, 1),
            block=(self.height * 8, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args):
        self.pack_forward_block(x, args, cute.arch.block_idx()[0])

    @cute.jit
    def pack_forward_block(self, x, args, block):
        outer, forward, sf = args
        lane = cute.arch.lane_idx()
        k = self.width
        tid = cute.arch.thread_idx()[0]
        wid = tid // 32
        r0 = block // (k // 64) * self.height
        c0 = block % (k // 64) * 64
        word, scale = self.encode_tile(x, outer, r0, c0, wid, lane)

        alloc = cutlass.memory.SmemAllocator()
        space = alloc.allocate_tensor(
            Uint32, cute.make_layout((self.height // 4, 32), stride=(32, 1))
        )
        sc = alloc.allocate_tensor(Uint32, cute.make_layout(self.height // 4))
        space[wid, lane ^ ((wid % 4) * 4)] = Uint32(word)
        if lane == 0:
            sc[wid] = Uint32(scale)
        cute.arch.sync_threads()
        local = tid // 8
        chunk = tid % 8
        part = chunk // 2
        loc = (local % 16 + chunk % 2 * 16) ^ (part * 4)
        f = space[local // 16 * 4 + part, loc]
        rf = self.forward_row(r0 + local, x.shape[0] // k)
        dest = rf * k + c0 + chunk * 8
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[forward.iterator + dest // 2, f],
        )
        if tid < self.height:
            a = Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sc[tid // 16 * 4 + j] << (j * 8)
            at = self.scale_offset(
                self.forward_row(r0 + tid, x.shape[0] // k) * k + c0, k
            )
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};", read_only_args=[sf.iterator + at, a]
            )


@dataclass(frozen=True)
class ReusePack:
    """Round both gradients and prepare only the dW partner."""

    partner: Prepare
    grad: Prepare

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        n = self.grad.extra + self.partner.extra + m * k // (128 * self.partner.cols)
        self.kernel(x, args, m, k).launch(
            grid=(n, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        block = cute.arch.block_idx()[0]
        if block < self.grad.extra:
            tmp, maximum, uniforms, dst, factors, f = args[-6:]
            idx = block * 128 + cute.arch.thread_idx()[0]
            scale = self.grad.rounder.tensor_scale(maximum)
            if idx == 0:
                factors[0] = scale
                factors[1] = f[0]
            self.grad.round4(tmp, scale, uniforms, dst, idx)
        elif block < self.grad.extra + self.partner.extra:
            self.partner.finish_scales(args, block - self.grad.extra)
        else:
            self.partner.transpose(
                x, args, m, k, block - self.partner.extra - self.grad.extra
            )
