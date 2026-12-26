# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Probe K512 private TMA stages and the warp-local store together.

Fragment ownership follows rtx.kernels.projection_resident. All four
18 KiB panels and all eight 1 KiB store buffers are disjoint. TMA
issuers can be math warps or extra warps. Each panel has exactly one
issuer and one 18 KiB transaction barrier, never recycled.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import cutlass.utils.blackwell_helpers as sm120_utils
import torch
from cutlass import Float32, Uint32, cute
from cutlass.cute import experimental as cute_ext
from cutlass.cute.experimental.math import dot_block_scaled
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_pipeline import WarpProjection
from rtx.kernels.projection_warp import NativePack

from . import compare_projection_bf16 as study

live = study.live
probe = study.slots.probe
BASE = (2, 2, 0)


class StaticProjection(WarpProjection):
    glu_scratch_elems = 8 * 2 * 128

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        lane = cute.arch.lane_idx()
        sm = partials.iterator + cute.arch.warp_idx() * 256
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
            # Complete all reads before the next writer reuses the panel.
            if cutlass.const_expr(panel >= 2):
                cute.arch.sync_warp()
            base = sm + (panel % 2) * 128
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

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mSFA: cute.Tensor,
        mSFB: cute.Tensor,
        mC_mnl: cute.Tensor,
        factor,
        tiled_mma: cute.TiledMma,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_smem_layout_staged: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        sA = cute_ext.allocate(
            self.a_dtype,
            cutlass.AddressSpace.smem,
            a_smem_layout_staged,
            alignment=self.buffer_align_bytes,
        )
        sB = cute_ext.allocate(
            self.b_dtype,
            cutlass.AddressSpace.smem,
            b_smem_layout_staged,
            alignment=self.buffer_align_bytes,
        )
        sSFA = cute_ext.allocate(
            self.sf_dtype,
            cutlass.AddressSpace.smem,
            sfa_smem_layout_staged,
            alignment=self.buffer_align_bytes,
        )
        sSFB = cute_ext.allocate(
            self.sf_dtype,
            cutlass.AddressSpace.smem,
            sfb_smem_layout_staged,
            alignment=self.buffer_align_bytes,
        )
        partials = cute_ext.allocate(
            cutlass.Float32,
            cutlass.AddressSpace.smem,
            cute.make_layout(self.glu_scratch_elems),
            alignment=16,
        )
        tile_coord_mnl = self.coord(cute.arch.block_idx()[0])
        bars = cute_ext.allocate(
            cutlass.Int64, cutlass.AddressSpace.smem, cute.make_layout(4), alignment=8
        )
        if tidx < 4:
            cute.arch.mbarrier_init(bars.iterator + tidx, 1)
        cute.arch.mbarrier_init_fence()
        nvvm.griddepcontrol("wait")
        cute.arch.sync_threads()
        if (warp_idx >= self.first) & (warp_idx < self.first + self.issuers):
            for part in cutlass.range_constexpr(4 // self.issuers):
                k = warp_idx - self.first + part * self.issuers
                bar = bars.iterator + k
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, 2 * (8192 + 1024))
                a = cute.zipped_divide(mA, (128, 128))
                b = cute.zipped_divide(mB, (128, 128))
                sa = cute.zipped_divide(mSFA, (128, 128))
                sb = cute.zipped_divide(mSFB, (128, 128))
                row, col, expert = tile_coord_mnl
                cute_ext.tma_load(
                    a[(None, None), (row, k, expert)],
                    sA[None, None, k],
                    bar.value,
                    update_expect_tx=False,
                )
                cute_ext.tma_load(
                    b[(None, None), (col, k, expert)],
                    sB[None, None, k],
                    bar.value,
                    update_expect_tx=False,
                )
                cute_ext.tma_load(
                    sa[(None, None), (row, k, expert)],
                    sSFA[None, None, k],
                    bar.value,
                    internal_type=cutlass.Int16,
                    update_expect_tx=False,
                )
                cute_ext.tma_load(
                    sb[(None, None), (col, k, expert)],
                    sSFB[None, None, k],
                    bar.value,
                    internal_type=cutlass.Int16,
                    update_expect_tx=False,
                )
        if warp_idx < 8:
            thr_mma = tiled_mma.get_slice(tidx % self.num_threads_per_wg)

            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)

            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])

            aview = sSFA
            bview = sSFB
            tCrSFA = sm120_utils.partition_fragment_SFA(
                aview[None, None, 0], thr_mma, tidx % self.num_threads_per_wg
            )
            tCrSFB = sm120_utils.partition_fragment_SFB(
                bview[None, None, 0], thr_mma, tidx % self.num_threads_per_wg
            )
            coords = thr_mma.partition_C(cute.make_identity_tensor((128, 128)))
            accumulators = cute.make_rmem_tensor(coords.shape, self.acc_dtype)
            mma_atom_k = tiled_mma.op.shape_mnk[2]
            num_k_blocks = self.tile_shape_mnk[2] // mma_atom_k
            atom_copy_ldmatrix_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4),
                self.a_dtype,
            )
            atom_copy_ldmatrix_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4),
                self.b_dtype,
            )
            smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_ldmatrix_A, tiled_mma)
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)

            thr_copy_ldmatrix_A = smem_tiled_copy_A.get_slice(
                tidx % self.num_threads_per_wg
            )
            thr_copy_ldmatrix_B = smem_tiled_copy_B.get_slice(
                tidx % self.num_threads_per_wg
            )
            tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
            tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
            tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
            tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

            atom_copy_SF = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.sf_dtype,
            )
            smem_tiled_copy_SFA = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            thr_copy_SFA = smem_tiled_copy_SFA.get_slice(tidx % self.num_threads_per_wg)
            thr_copy_SFB = smem_tiled_copy_SFB.get_slice(tidx % self.num_threads_per_wg)
            tCrSFA_copy_view = thr_copy_SFA.retile(tCrSFA)
            tCrSFB_copy_view = thr_copy_SFB.retile(tCrSFB)

            mma_atom = cute.make_mma_atom(tiled_mma.op)

            tCsSFA_copy_view = thr_copy_SFA.partition_S(aview)
            tCsSFB_copy_view = thr_copy_SFB.partition_S(bview)
            accumulators.fill(0.0)
            for stage_idx in cutlass.range_constexpr(4):
                cute.arch.mbarrier_wait(bars.iterator + stage_idx, 0)
                tCsA_p = tCsA_copy_view[None, None, None, stage_idx]
                tCsB_p = tCsB_copy_view[None, None, None, stage_idx]
                tCsSFA_stage = tCsSFA_copy_view[None, None, None, stage_idx]
                tCsSFB_stage = tCsSFB_copy_view[None, None, None, stage_idx]
                tCsSFA_f = cute.filter_zeros(tCsSFA_stage)
                tCsSFB_f = cute.filter_zeros(tCsSFB_stage)
                tCrSFA_f = cute.filter_zeros(tCrSFA_copy_view)
                tCrSFB_f = cute.filter_zeros(tCrSFB_copy_view)

                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    cute.copy(
                        smem_tiled_copy_A,
                        tCsA_p[None, None, k_block_idx],
                        tCrA_copy_view[None, None, k_block_idx],
                    )
                    cute.copy(
                        smem_tiled_copy_B,
                        tCsB_p[None, None, k_block_idx],
                        tCrB_copy_view[None, None, k_block_idx],
                    )
                    cute.copy(
                        smem_tiled_copy_SFA,
                        tCsSFA_f[None, None, k_block_idx],
                        tCrSFA_f[None, None, k_block_idx],
                    )
                    cute.copy(
                        smem_tiled_copy_SFB,
                        tCsSFB_f[None, None, k_block_idx],
                        tCrSFB_f[None, None, k_block_idx],
                    )

                    dot_block_scaled(
                        mma_atom,
                        tCrA[None, None, k_block_idx],
                        tCrSFA[None, None, k_block_idx],
                        tCrB[None, None, k_block_idx],
                        tCrSFB[None, None, k_block_idx],
                        accumulators,
                    )

            self.store_glu(
                accumulators, coords, mC_mnl, factor, tile_coord_mnl, 0, partials
            )


def plans():
    yield BASE
    for stripe in (2, 1):
        for issuers in (1, 2, 4):
            for extra in (0, issuers):
                yield stripe, extra, issuers


def product(spec):
    stripe, extra, issuers = spec
    cls = WarpProjection
    if issuers:
        cls = type(
            f"Static{extra}x{issuers}",
            (StaticProjection,),
            {"issuers": issuers, "first": 8 if extra else 0},
        )
    return probe.compile_variant(
        4, 2, 4 if issuers else 2, 64, 64, 2, stripe, 1, kernel=cls, loader_warps=extra
    )


def capture(inputs, op, spec):
    fn = product(spec)
    adapter = SimpleNamespace(
        product=lambda _: fn,
        compact=SimpleNamespace(pack=lambda *_: NativePack(512, True)),
    )
    with patch.object(live, "slots", adapter):
        return study.capture_standard(inputs, op, spec)


def sources():
    files = [
        __file__,
        "rtx/kernels/projection_warp.py",
        "rtx/kernels/projection_pipeline.py",
        "rtx/kernels/pingpong.py",
        probe.__file__,
    ]
    return {
        **study.sources(),
        **{p.name: sha256(p.read_bytes()).hexdigest() for p in map(Path, files)},
    }


def run(reverse, screen):
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with patch.object(live, "slots", adapter), patch.object(live, "capture", capture):
        if screen:
            return study.compare.run(screen, reverse)
        return live.run(reverse, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--screen", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
