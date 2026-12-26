"""Compiled D512 SiTU backward with 32 balanced H128 experts on SM120."""

from functools import lru_cache

import cutlass
from cutlass import BFloat16, Float4E2M1FN, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4Problem
from ..configs.pingpong import pingpong_config
from .nvfp4_gemm import _fake_nvfp4_scales
from .nvfp4_rng import philox4x32
from .pingpong import PingPongGemm
from .situ_eden import Prepare
from .situ_eden_adjoint import Hidden
from .situ_partner_tile import PartnerTile


class Seeded(Prepare):
    """Inductor 2.15 uses one Philox counter per logical FP32 element."""

    def __init__(self, base, offset):
        super().__init__(*base._compile_key)
        self.offset = offset
        self._compile_key = (*self._compile_key, offset)

    @cute.jit
    def scale_draws(self, seed, i):
        draws = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            bits = philox4x32(seed, self.offset + i + j, 0)[0].bitcast(Int32)
            draws[j] = (bits ^ (bits >> 31)).to(Float32) * Float32(4.6566127342e-10)
        return draws


class Restore(PartnerTile):
    """Emit the restore vector alongside rounding. Each row has a single writer."""

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        tid = cute.arch.thread_idx()[0]
        extra = self.grad.extra + self.partner.extra
        # Run the independent transpose CTAs first.
        block = (cute.arch.block_idx()[0] + extra) % (m * k // (64 * self.cols) + extra)
        if block < self.grad.extra:
            if tid < 128:
                tmp, maximum, key, dst, f, r, factors = args[-7:]
                idx = block * 128 + tid
                scale = self.grad.rounder.tensor_scale(maximum)
                if idx < m:
                    factors[idx] = nvvm.inline_ptx_hl(
                        "div.full.f32 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Float32],
                        read_only_args=[scale * f[0], r[idx]],
                    )
                self.grad.round4(tmp, scale, key, dst, idx)
        elif block < extra:
            if tid < 128:
                self.partner.finish_scales(args, block - self.grad.extra)
        else:
            self.transpose(x, args, m, k, block - extra)


@lru_cache(maxsize=16)
def compile_product(role, capacity):
    """Keep the four shapes private to matched E32 backward sites."""
    c = capacity
    if c not in (512, 1024, 2048, 4096):
        raise ValueError("Expected 512, 1024, 2048 or 4096 slots per expert")
    m, n, k = {
        "hidden": (c, 128, 512),
        "down": (512, 128, c),
        "gate": (256, 512, c),
        "dx": (c, 512, 256),
    }[role]
    hidden = role == "hidden"
    dx = role == "dx"
    swizzled = dx or (role == "gate" and c >= 1024)
    cfg = pingpong_config(
        fp4=True, tile_k=256 if dx else 128, swizzle=2 if swizzled else 1
    )
    cls = Hidden if hidden else PingPongGemm
    op = cls(
        NVFP4Problem(m, n, k),
        cfg,
        outer_factor_mode="expert_row" if dx else "pair",
        experts=32,
    )
    if hidden:
        op.glu_scratch_elems = 4
    else:
        op.order_depth = 1
        op.defer_store_tail = True
        op.epi_tile = (64, 64)
        op.epi_stage = 2 if dx else 4
        if dx:
            # Leave SMs available for concurrent gate/up dW.
            op.blocks = min(op.blocks, 128)
        else:
            op.ab_stage = 2 if c == 512 else 3

    def matrix(dtype, rows, cols):
        return cute.runtime.make_fake_tensor(
            dtype, (rows, cols), stride=(cols, 1), assumed_align=16
        )

    return cute.compile(
        op,
        matrix(Float4E2M1FN, m * 32, k),
        matrix(Float4E2M1FN, n * 32, k),
        _fake_nvfp4_scales(m * 32, k, cfg),
        _fake_nvfp4_scales(n * 32, k, cfg),
        matrix(Float32 if hidden else BFloat16, m * 32, n),
        cute.runtime.make_fake_tensor(
            Float32, (m * 32 if dx else 2,), stride=(1,), assumed_align=4
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
