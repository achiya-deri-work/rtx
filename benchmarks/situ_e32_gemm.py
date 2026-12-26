"""E32 equal-capacity grouped GEMM probes.

Every expert owns independent contiguous tile rows. Tile (i,j,e) reads
A[e,i*T:i*T+T] and B[e,j*128:j*128+128] and all K, in original order.
The 64-row variant loads both halves of each 128-row scale tile and uses
the existing half selector. Hidden writes matched pairs to the 8x8 layout.
A/B storage is released by the consuming group after the last load.
Wide C stores use private slots per group, acquired before overwrite and
drained on group exit. Direct stores have no shared output storage.
"""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import cutlass
from cutlass import BFloat16, Float4E2M1FN, Float32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.kernels import nvfp4_gemm as gemm
from rtx.kernels import situ_eden_adjoint as adj
from rtx.kernels.pingpong import PingPongGemm

from . import situ_axis_pairs


def problem(role, c):
    if c not in (512, 1024):
        raise ValueError("Expected 512 or 1024 expert slots")
    return NVFP4Problem(
        *{
            "hidden": (c, 128, 512),
            "down": (512, 128, c),
            "gate": (256, 512, c),
            "dx": (c, 512, 256),
        }[role]
    )


class SmallHidden(adj.Hidden):
    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        scale = factors[0] * factors[1]
        for j in cutlass.range_constexpr(cute.size(acc) // 2):
            row = tile[2] * self.m + tile[0] * self.tile_shape_mnk[0] + coords[2 * j][0]
            col = coords[2 * j][1]
            nvvm.inline_ptx_hl(
                "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[
                    out.iterator + adj.offset(row, col, self.n),
                    acc[2 * j] * scale,
                    acc[2 * j + 1] * scale,
                ],
            )


def choices(role):
    if role == "hidden":
        return (
            "base",
            "h128",
            "h128half",
            "h128half3",
            "h256half",
            "h128half2",
            "h256low",
        )
    keys = ["base", "wide", "short", "wide128", "free", "wide256", "k256"]
    if role != "dx":
        keys += ["half", "halfwide"]
    if role != "down":
        keys += ["mwide", "swide", "s256"]
    if role == "dx":
        keys += [
            "full256",
            "s256low",
            "full256low",
            "widelow",
            "freefull256",
            "full256short",
            "sshort",
            "s128",
        ]
    return keys


@lru_cache(maxsize=96)
def compile_case(role, c, name):
    if name not in choices(role):
        raise ValueError("Unregistered E32 GEMM")
    p = problem(role, c)
    hidden = role == "hidden"
    cfg = pingpong_config(
        fp4=True,
        tile_k=256 if "256" in name or hidden and name == "base" else 128,
        raster="m" if name == "mwide" else "n",
        swizzle=4
        if "full256" in name
        else (2 if name in ("swide", "sshort", "s128", "s256", "s256low") else 1),
    )
    mode = "expert_row" if role == "dx" else "pair"
    if name == "base":
        if hidden:
            return adj.compile_hidden(c, 128, 512, experts=32)
        return gemm.compile_nvfp4_grouped_gemm(
            p, cfg, experts=32, outer_factor_mode=mode
        )
    kernel = SmallHidden if hidden else PingPongGemm
    op = kernel(p, cfg, outer_factor_mode=mode, experts=32)
    if "half" in name:
        op.tile_shape_mnk = (64, 128, cfg.tile_k)
        op.tiles_m = p.m // 64
        op.count = op.tiles_m * op.tiles_n * op.experts
        op.blocks = min(op.count, 170)
    if hidden:
        op.glu_scratch_elems = 4
        if name.endswith(("2", "3")):
            op.ab_stage = int(name[-1])
        if name == "h256low":
            op.blocks = min(128, op.blocks)
    elif name != "k256":
        op.order_depth = 1
        op.defer_store_tail = True
        if name.endswith("low"):
            op.blocks = min(op.blocks, 128)
        if name not in ("free", "half", "freefull256"):
            op.epi_tile = (64, 64)
            op.epi_stage = 2 if name in ("wide128", "s128") or "256" in name else 4
            if op.epi_stage == 4:
                op.ab_stage = 2 if name in ("short", "sshort") else 3
            if name == "full256short":
                op.ab_stage = 1

    def matrix(dtype, m, k):
        return cute.runtime.make_fake_tensor(
            dtype, (m, k), stride=(k, 1), assumed_align=16
        )

    m, n, k = p.m * 32, p.n, p.k
    return cute.compile(
        op,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, n * 32, k),
        gemm._fake_nvfp4_scales(m, k, cfg),
        gemm._fake_nvfp4_scales(n * 32, k, cfg),
        matrix(Float32 if hidden else BFloat16, m, n),
        cute.runtime.make_fake_tensor(
            Float32, (m if role == "dx" else 2,), stride=(1,), assumed_align=4
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


@contextmanager
def schedule(c, names):
    selected = {k: compile_case(k, c, v) for k, v in names.items()}
    original = gemm.compile_nvfp4_grouped_gemm
    hits = set()

    def dispatch(p, cfg, *, experts, outer_factor_mode, **kw):
        if experts == 32 and not kw:
            for role in ("gate", "down", "dx"):
                if (
                    role in selected
                    and p == problem(role, c)
                    and outer_factor_mode == ("expert_row" if role == "dx" else "pair")
                ):
                    hits.add(role)
                    return selected[role]
        return original(
            p, cfg, experts=experts, outer_factor_mode=outer_factor_mode, **kw
        )

    hidden = adj.compile_hidden

    def choose(m, h, k, alternating=False, experts=1):
        if (m, h, k, alternating, experts) == (
            c,
            128,
            512,
            False,
            32,
        ) and "hidden" in selected:
            hits.add("hidden")
            return selected["hidden"]
        return hidden(m, h, k, alternating, experts)

    with (
        patch.object(gemm, "compile_nvfp4_grouped_gemm", dispatch),
        patch.object(situ_axis_pairs, "compile_nvfp4_grouped_gemm", dispatch),
        patch.object(adj, "compile_hidden", choose),
    ):
        yield
    assert hits == set(names), (hits, names)
