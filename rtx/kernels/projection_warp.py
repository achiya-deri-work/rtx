"""Joint K512 4/6 encoding and warp-local BF16 output for SM120.

The NVFP4 input payload and scale layouts match HandoffPack. A warp
exchanges one 16x16 output panel at a time via four m8n8 stores to
private shared memory. The low half warp writes one aligned 32-byte
vector per row. Panels do not alias and there is no inter-warp wait.
"""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .eden_projection import HandoffPack


@dataclass(frozen=True)
class NativePack(HandoffPack):
    """Two BF16 residuals per FMA, both errors squared and summed in FP32."""

    pack_warps = 12

    @cute.jit
    def pack(self, src, q, s, warp, outer):
        lane = cute.arch.lane_idx()
        # A warp produces four rows x 64. Lanes i and i+16 share a scale.
        row = ((warp >> 8) << 7) | ((warp >> 1) & 31) | ((lane & 12) << 3)
        col = (
            ((warp & 192) << 1)
            | ((warp & 1) << 6)
            | ((lane & 3) << 4)
            | ((lane & 16) >> 1)
        )
        off = (row << 9) | col
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[src.iterator + off],
        )
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = (words[j] << 16).bitcast(Float32)
            values[2 * j + 1] = (words[j] & Uint32(0xFFFF0000)).bitcast(Float32)
        # Max on BF16 magnitudes before expanding the exponent for /4, /6.
        h = nvvm.inline_ptx_hl(
            "{.reg .b32 a,b,c,d; and.b32 a, {$r0}, 0x7fff7fff; and.b32 b, {$r1}, 0x7fff7fff; "
            "and.b32 c, {$r2}, 0x7fff7fff; and.b32 d, {$r3}, 0x7fff7fff; "
            "max.NaN.bf16x2 a,a,b; max.NaN.bf16x2 c,c,d; max.NaN.bf16x2 {$w0},a,c;}",
            write_only_types=[Uint32],
            read_only_args=list(words),
        )
        h = cutlass.max(h << 16, h & Uint32(0xFFFF0000))
        peak = cutlass.max(h, cute.arch.shuffle_sync_bfly(h, 16)).bitcast(Float32)
        codes = nvvm.inline_ptx_hl(
            "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[Int16],
            read_only_args=[
                peak * (Float32(1 / 6) / outer),
                peak * (Float32(1 / 4) / outer),
            ],
        )
        c6 = cutlass.max(Int32(codes) & 255, Int32(8))
        c4 = cutlass.max((Int32(codes) >> 8) & 255, Int32(8))
        bias = outer.bitcast(Int32) - Int32(7 << 23)
        e6, word = self._candidate(values, (bias + (c6 << 20)).bitcast(Float32), False)
        e4, alt = self._candidate(values, (bias + (c4 << 20)).bitcast(Float32), False)
        scale = c6
        if e4 < e6:
            scale, word = c4, alt
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (off >> 1), word],
        )
        if lane < 16:
            s[((warp >> 6) << 10) | ((warp & 1) << 9) | ((warp & 62) << 3) | lane] = (
                Uint8(scale)
            )

    @cute.jit
    def _local_candidate(self, values, factor):
        inv = nvvm.inline_ptx_hl(
            "{.reg .f32 r,d,nr; rcp.approx.ftz.f32 r, {$r0}; "
            "neg.f32 nr,r; fma.rn.f32 d, nr, {$r0}, 0f3F800000; fma.rn.f32 {$w0},d,r,r;}",
            write_only_types=[Float32],
            read_only_args=[factor],
        )
        loss, word = Float32(0), Int32(0)
        for j in cutlass.range_constexpr(4):
            a, b = values[2 * j], values[2 * j + 1]
            l, r = a * inv, b * inv
            pair = Int32(self._quantize_pair(l, r))
            word |= (pair & 255) << (8 * j)
            packed = nvvm.inline_ptx_hl(
                "{.reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, {$r0}; cvt.rn.bf16x2.e2m1x2 {$w0},a;}",
                write_only_types=[Uint32],
                read_only_args=[pair],
            )
            # q*s is exact in BF16. Every nonzero reconstruction is
            # within a factor of two of the input unless both fits
            # saturate to the same scale. See the study for the proof.
            error = nvvm.inline_ptx_hl(
                "{.reg .b32 v,s; prmt.b32 v, {$r0}, {$r1}, 0x7632; "
                "prmt.b32 s, {$r2}, {$r2}, 0x3232; fma.rn.bf16x2 {$w0}, {$r3}, s, v;}",
                write_only_types=[Uint32],
                read_only_args=[a, b, -factor, packed],
            )
            da = (error << 16).bitcast(Float32)
            db = (error & Uint32(0xFFFF0000)).bitcast(Float32)
            loss += da * da + db * db
        return loss, word


@dataclass(frozen=True)
class FrontPack(NativePack):
    """K512, M4096, N512 only. Give the earliest 2,048 warps two jobs."""

    pack_warps = 4

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args).launch(
            grid=(7168 // self.pack_warps, 1, 1),
            block=(32 * self.pack_warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args):
        w, f, qx, sx, qw, sw = args
        nvvm.griddepcontrol("launch_dependents")
        warp = cute.arch.block_idx()[0] * self.pack_warps + cute.arch.warp_idx()
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (warp == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        # W has 1,024 jobs. X has two disjoint ranges, [0,6144)
        # and [6144,8192). The consumer must wait for both to finish.
        if warp < 1024:
            self.pack(w, qw, sw, warp, fw)
        else:
            self.pack(x, qx, sx, warp - 1024, fx)
        if warp < 2048:
            self.pack(x, qx, sx, warp + 6144, fx)


class WarpStore:
    # Use the same register epilogue hook as VectorStore. Output addresses
    # use the full logical N stride, independent of the hook's descriptor.
    glu = True
    glu_scratch_elems = 8 * 8 * 128
    threads_per_cta = 320
    static_registers = True

    def _setup_groups(self):
        pass

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        lane = cute.arch.lane_idx()
        sm = partials.iterator + cute.arch.warp_idx() * 1024
        for panel in cutlass.range_constexpr(8):
            # Two M fragments by four N pairs. Reorder the four
            # accumulator pairs into the stmatrix register order.
            pos = panel // 2 * 16 + panel % 2 * 4
            pairs = cute.make_rmem_tensor(4, Uint32)
            for j in cutlass.range_constexpr(4):
                p = pos + j % 2 * 2 + j // 2 * 8
                pairs[j] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                    write_only_types=[Uint32],
                    read_only_args=[
                        acc[p] * Float32(1 / 131072),
                        acc[p + 1] * Float32(1 / 131072),
                    ],
                )
            base = sm + panel * 128
            nvvm.inline_ptx_hl(
                "stmatrix.sync.aligned.m8n8.x4.shared.b16 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[
                    (base + (lane ^ ((lane >> 2) & 4)) * 4).toint(),
                    pairs[0],
                    pairs[1],
                    pairs[2],
                    pairs[3],
                ],
            )
            cute.arch.sync_warp()
            if lane < 16:
                row = tile[0] * 128 + coords[pos][0] - lane // 4 + lane
                col = tile[1] * 128 + coords[pos][1] - lane % 4 * 2
                a = self.read_vector(base + lane * 4)
                b = self.read_vector(base + ((lane ^ 4) + 16) * 4)
                nvvm.inline_ptx_hl(
                    "st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
                    read_only_args=[out.iterator + row * self.n + col, *a, *b],
                )

    @cute.jit
    def read_vector(self, ptr):
        return nvvm.inline_ptx_hl(
            "ld.shared.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[ptr.toint()],
        )
