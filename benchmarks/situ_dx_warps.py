"""Use the three spare producer warps of E32 dW for ordered input gradients."""

from functools import lru_cache

import cutlass
from cutlass import BFloat16, Float4E2M1FN, Float32, Int32, Int64, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.kernels.nvfp4_gemm import _fake_nvfp4_scales
from rtx.kernels.pingpong import PingPongGemm
from rtx.kernels.situ_eden import vector_load_ptx


def store_ptx(width):
    src = ", ".join(f"{{$r{i}}}" for i in range(1, width + 1))
    return f"st.global.v{width}.b32 [{{$r0}}], {{ {src} }};"


class Fused(PingPongGemm):
    side_warps = True

    @cute.jit
    def side_task(self, local, args):
        source, inverse, out = args
        lane = cute.arch.lane_idx()
        warp = cute.arch.block_idx()[0] * 3 + local
        groups = self.tokens * (16 // self.values)
        for base in cutlass.range(
            warp * self.batch, groups, self.blocks * 3 * self.batch, unroll=1
        ):
            group_id = base + lane // 4
            row = Int32(-1)
            if (lane < 4 * self.batch) & (group_id < groups):
                row = Int32(inverse[group_id // (16 // self.values) * 4 + lane % 4])
            for offset in cutlass.range(self.batch, unroll=self.unroll):
                group = base + offset
                if group < groups:
                    self.reduce(source, out, lane, group, row, offset)

    @cute.jit
    def reduce(self, source, out, lane, group, row, offset):
        token = group // (16 // self.values)
        col = (group % (16 // self.values) * 32 + lane) * self.values
        accum = cute.make_rmem_tensor(self.values, Float32)
        accum.fill(Float32(0))
        for i in cutlass.range_constexpr(4):
            r = cute.arch.shuffle_sync(row, 4 * offset + i)
            valid = (r >= 0) & (r < 4 * self.tokens)
            safe = r if valid else Int32(0)
            words = nvvm.inline_ptx_hl(
                vector_load_ptx(self.values // 2, "b32", self.evict),
                write_only_types=[Uint32] * (self.values // 2),
                read_only_args=[source.iterator + safe * 512 + col],
            )
            for j in cutlass.range_constexpr(self.values // 2):
                word = words[j] if valid else Uint32(0)
                accum[2 * j] += Float32(Uint16(word).bitcast(BFloat16))
                accum[2 * j + 1] += Float32(Uint16(word >> 16).bitcast(BFloat16))
        data = cute.make_rmem_tensor(self.values // 2, Uint32)
        for j in cutlass.range_constexpr(self.values // 2):
            data[j] = nvvm.inline_ptx_hl(
                "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[Uint32],
                read_only_args=[accum[2 * j], accum[2 * j + 1]],
            )
        nvvm.inline_ptx_hl(
            store_ptx(self.values // 2),
            read_only_args=[out.iterator + token * 512 + col]
            + [data[j] for j in range(self.values // 2)],
        )


@lru_cache(maxsize=16)
def compile_warps(c, values, blocks, layout):
    if (
        c not in (512, 1024)
        or abs(values) not in (4, 8, 16)
        or blocks not in (128, 170)
    ):
        raise ValueError("Invalid E32 side warp geometry")
    cfg = pingpong_config(fp4=True, tile_k=128)
    op = Fused(NVFP4Problem(256, 512, c), cfg, experts=32, outer_factor_mode="pair")
    op.tokens = c * 8
    op.values = abs(values)
    op.evict = values < 0
    op.blocks = blocks
    op.batch, op.unroll = (
        (1, 1) if layout == "base" else (int(layout[1]), int(layout[2]))
    )
    assert op.batch in (1, 2, 4, 8) and op.unroll in (1, 2, 4)

    def mat(t, m, k):
        return cute.runtime.make_fake_tensor(t, (m, k), stride=(k, 1), assumed_align=16)

    def vec(t, n, a):
        return cute.runtime.make_fake_tensor(t, (n,), stride=(1,), assumed_align=a)

    return cute.compile(
        op,
        mat(Float4E2M1FN, 8192, c),
        mat(Float4E2M1FN, 16384, c),
        _fake_nvfp4_scales(8192, c, cfg),
        _fake_nvfp4_scales(16384, c, cfg),
        mat(BFloat16, 8192, 512),
        (
            vec(Float32, 2, 4),
            (
                vec(BFloat16, 32 * c * 512, 32),
                vec(Int64, 8 * c * 4, 8),
                vec(BFloat16, 8 * c * 512, 32),
            ),
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --opt-level 3 --ptxas-options '-O3 -v --maxrregcount={cfg.maxrregcount}'",
    )
