"""D1024 shared SiTU training primitives for SM120."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .nvfp4_rng import philox4x32
from .situ_eden import Codec, Prepare, vector_load_ptx
from .situ_eden_peaks import _warp_max


@dataclass(frozen=True)
class RowPack(Codec):
    """A CTA equalizes and encodes a D1024 token without a global peak pass."""

    hint: bool = True

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.pack(x, args).launch(grid=(m, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def pack(self, x, args):
        outer, r, f, q, s = args
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        start = (tid // 32) * 256
        col = start + lane % 16 * 16 + lane // 16 * 8
        words = nvvm.inline_ptx_hl(
            vector_load_ptx(4, "b32", self.hint),
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + row * 1024 + col],
        )
        bits = Int32(0)
        for i in cutlass.range_constexpr(4):
            w = Int32(words[i])
            bits = cutlass.max(bits, w & 0x7FFF)
            bits = cutlass.max(bits, (w >> 16) & 0x7FFF)
        bits = _warp_max(bits)
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(Int32, cute.make_layout(4))
        if lane == 0:
            scratch[tid // 32] = bits
        cute.arch.sync_threads()
        p = (_warp_max(scratch[lane % 4]) << 16).bitcast(Float32)
        a = cute.arch.fmax(p, Float32(2**-12), nan=True)
        # Keep sqrt(amax) in the usual range. Cap the normalized peak
        # at 3 so the larger /4 candidate fits E4M3 (3 * 512 / 4 = 384).
        eq = cute.arch.fmax(cute.math.sqrt(a), p * Float32(1 / 3), nan=True)
        fx = Float32(1 / 512)
        if tid == 0:
            r[row] = eq
            if row == 0:
                f[0] = fx
                f[1] = outer[0]
                f[2] = Float32(1 / 16)
                f[3] = outer[1]
        inv = Float32(1) / eq
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32) * inv
            values[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32) * inv
        word, scale = self.encode46(values, fx, False)
        payload = cute.arch.shuffle_sync(word, lane // 2 + lane % 2 * 16)
        codes = Uint32(scale)
        codes |= cute.arch.shuffle_sync_bfly(codes, 1) << 8
        codes |= cute.arch.shuffle_sync_bfly(codes, 2) << 16
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (row * 1024 + start) // 2 + lane * 4, payload],
        )
        if (lane < 16) & (lane % 4 == 0):
            pos = self.scale_offset(row * 1024 + col, 1024)
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};", read_only_args=[s.iterator + pos, codes]
            )


@dataclass(frozen=True)
class Repack(Codec):
    """Decode 128 rows once. The XOR layout gives eight lanes a column for RHT128."""

    cols: int = 32
    threads: int = 256
    hint: bool = False
    vpl = 16
    ptx_pairs = False
    wide_candidate = Prepare.wide_candidate
    wide_fit = Prepare.wide_fit

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.pack(x, args, m, d).launch(
            grid=(m // 128 * (d // self.cols), 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.jit
    def swizzle(self, r, c):
        return (
            (c % 16 * (self.cols // 16) + c // 16)
            ^ ((r % 8) * (self.cols // 16))
            ^ ((r // 16) * 4)
            ^ (c % 4)
        )

    @cute.kernel
    def pack(self, x, args, m: Int32, d: Int32):
        s, f, signs, q, t = args
        bid = cute.arch.block_idx()[0]
        row = bid // (d // self.cols) * 128
        col = bid % (d // self.cols) * self.cols
        tid = cute.arch.thread_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((128, self.cols), stride=(self.cols, 1))
        )
        for i in cutlass.range_constexpr(8 * self.cols // self.threads):
            u = tid + i * self.threads
            r, c = u // (self.cols // 16), u % (self.cols // 16) * 16
            at = (row + r) * d + col + c
            v = nvvm.inline_ptx_hl(
                vector_load_ptx(2, "b32", self.hint),
                write_only_types=[Uint32] * 2,
                read_only_args=[x.iterator + at // 2],
            )
            factor = s[self.scale_offset(at, d)].bitcast(Float8E4M3FN).to(Float32) * f[0]
            if signs[r] < Float32(0.5):
                factor = -factor
            for j in cutlass.range_constexpr(8):
                p, b = self._decode_native_pair(Int32(v[j // 4] >> ((j % 4) * 8)))
                scratch[r, self.swizzle(r, c + 2 * j)] = p * factor
                scratch[r, self.swizzle(r, c + 2 * j + 1)] = b * factor
        cute.arch.sync_threads()
        for i in cutlass.range(0, 8 * self.cols // self.threads, unroll=1):
            r, c = tid % 8 * 16, tid // 8 + i * (self.threads // 8)
            vals = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                vals[j] = scratch[r + j, self.swizzle(r + j, c)]
            self.wide_rotate(vals, signs, presigned=True)
            at = (col + c) * m + row + r
            code = self.wide_fit(vals, f[0] * Float32(32), q, at)
            t[self.scale_offset(at, m)] = code


class ScaleDraws(Prepare):
    """Four consecutive scales share one Philox packet, with a stream per operand."""

    def __init__(self, base, axis):
        super().__init__(*base._compile_key)
        self.axis = axis
        self._compile_key = (*self._compile_key, axis)

    @cute.jit
    def scale_draws(self, seed, i):
        words = philox4x32(seed, i // 4, self.axis)
        result = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            result[j] = (words[j] >> Uint32(8)).to(Float32) * Float32(2**-24)
        return result
