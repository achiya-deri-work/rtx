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

# Schedule and fragment operations adapted from rtx/kernels/pingpong.py.
"""Four independent SM120 K128 stages with one consumer group."""

import cutlass
import cutlass.utils.blackwell_helpers as sm120_utils
from cutlass import BFloat16, Float32, Uint16, Uint32, cute
from cutlass.cute import experimental as cute_ext
from cutlass.cute.experimental.math import dot_block_scaled
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .eden_projection import HandoffPack


class ResidentStages:
    """Each of eight warps both issues copies and computes.

    Thread t -> row t//4 and t//4+64, 16-byte sector t%4 in each operand.
    In each K128 stage the first two warps copy A scales and the next two B.
    Four committed groups own independent 18 KiB ranges, no reuse. Wait for
    group k and synchronize the CTA before reading its MMA fragments.
    """

    threads_per_cta = 256
    reuse_a = False
    fixed_output = False
    inline_x = False
    inline_w = False

    @cute.jit
    def encode_panel(
        self, src, dst, layout, dsf, block, t, stage: cutlass.Constexpr, outer
    ):
        # Eight warps cover 64 pack jobs in eight passes. The two lanes
        # 16 apart own the low and high words of one K16 scale block.
        codec = HandoffPack(512, True)
        lane = t % 32
        for turn in cutlass.range(8, unroll=1):
            job = t // 32 + 8 * turn
            row = job // 2 + lane % 16 // 4 * 32
            col = job % 2 * 64 + lane % 4 * 16 + lane // 16 * 8
            offset = (block * 128 + row) * 512 + stage * 128 + col
            data = nvvm.inline_ptx_hl(
                "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Uint32] * 4,
                read_only_args=[src.iterator + offset],
            )
            values = cute.make_rmem_tensor(8, Float32)
            for j in cutlass.range_constexpr(4):
                values[2 * j] = Uint16(data[j]).bitcast(BFloat16).to(Float32)
                values[2 * j + 1] = Uint16(data[j] >> 16).bitcast(BFloat16).to(Float32)
            word, scale = codec.encode46(values, outer, False)
            byte = layout.outer((row, col, stage)) // 2
            ptr = cute.recast_ptr(dst.iterator, dtype=Uint32)
            ptr[(byte ^ ((byte >> 3) & 48)) // 4] = Uint32(word)
            if lane < 16:
                cute.recast_ptr(dsf.iterator, dtype=cutlass.Uint8)[
                    stage * 1024 + job % 2 * 512 + job // 2 * 16 + lane
                ] = scale

    @cute.jit
    def stage(
        self,
        src,
        dst,
        layout,
        sf,
        dsf,
        block,
        t,
        stage: cutlass.Constexpr,
        start: cutlass.Constexpr,
    ):
        for i in cutlass.range_constexpr(2):
            row = t // 4 + i * 64
            col = t % 4 * 32
            offset = (block * 128 + row) * 512 + stage * 128 + col
            ptr = cute.recast_ptr(dst.iterator, dtype=cutlass.Uint8)
            gp = cute.recast_ptr(src.iterator, dtype=cutlass.Uint8)
            # SM120 SW64 swizzles bytes, not logical nibbles.
            byte_offset = layout.outer((row, col, stage)) // 2
            nvvm.cp_async_shared_global(
                ptr + (byte_offset ^ ((byte_offset >> 3) & 48)),
                gp + offset // 2,
                16,
                "cg",
            )
        if t // 64 == start:
            byte = (t % 64) * 16
            nvvm.cp_async_shared_global(
                dsf.iterator + stage * 1024 + byte,
                sf.iterator + block * 4096 + stage * 1024 + byte,
                16,
                "cg",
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
        if cutlass.const_expr(self.reuse_a):
            # Four 128x128 FP4 input panels occupy exactly one BF16 output
            # tile. Replace the pointer swizzle for the wider BF16 elements.
            sC = cute.make_tensor(
                cute.recast_ptr(
                    sA.iterator, epi_smem_layout_staged.inner, dtype=self.c_dtype
                ),
                epi_smem_layout_staged.outer,
            )
        else:
            sC = cute_ext.allocate(
                self.c_dtype,
                cutlass.AddressSpace.smem,
                epi_smem_layout_staged,
                alignment=self.buffer_align_bytes,
            )

        tile_coord_mnl = self.coord(cute.arch.block_idx()[0])
        if cutlass.const_expr(self.load == "parallel"):
            # Warp k owns all four descriptors for K tile k. No buffer wraps.
            bars = cute_ext.allocate(
                cutlass.Int64,
                cutlass.AddressSpace.smem,
                cute.make_layout(4),
                alignment=8,
            )
            if tidx < 4:
                cute.arch.mbarrier_init(bars.iterator + tidx, 1)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.wait_for_pack):
                nvvm.griddepcontrol("wait")
            cute.arch.sync_threads()
            if warp_idx < 4:
                k = warp_idx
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
        else:
            if cutlass.const_expr(self.wait_for_pack):
                nvvm.griddepcontrol("wait")
                cute.arch.sync_threads()
            for k in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.inline_x):
                    self.encode_panel(
                        factor[0],
                        sA,
                        a_smem_layout_staged,
                        sSFA,
                        tile_coord_mnl[0],
                        tidx,
                        k,
                        Float32(1 / 128),
                    )
                else:
                    self.stage(
                        mA,
                        sA,
                        a_smem_layout_staged,
                        mSFA,
                        sSFA,
                        tile_coord_mnl[0],
                        tidx,
                        k,
                        0,
                    )
                if cutlass.const_expr(self.inline_w):
                    self.encode_panel(
                        factor[1],
                        sB,
                        b_smem_layout_staged,
                        sSFB,
                        tile_coord_mnl[1],
                        tidx,
                        k,
                        Float32(1 / 1024),
                    )
                else:
                    self.stage(
                        mB,
                        sB,
                        b_smem_layout_staged,
                        mSFB,
                        sSFB,
                        tile_coord_mnl[1],
                        tidx,
                        k,
                        1,
                    )
                cute.arch.cp_async_commit_group()
        tiler_mn = (self.tile_shape_mnk[0], self.tile_shape_mnk[1])
        gC_mn_tiled = cute.zipped_divide(mC_mnl, tiler_mn)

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
        gC_mnl = cute.local_tile(
            mC_mnl,
            cute.slice_(self.tile_shape_mnk, (None, None, 0)),
            (None, None, None),
        )
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tCgC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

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
            if cutlass.const_expr(self.load == "parallel"):
                cute.arch.mbarrier_wait(bars.iterator + stage_idx, 0)
            else:
                cute.arch.cp_async_wait_group(3 - stage_idx)
                cute.arch.sync_threads()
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
        if cutlass.const_expr(self.reuse_a):
            # Every TMA arrival and every warp's last A read must precede
            # any generic-proxy overwrite, including the first output panel.
            cute.arch.sync_threads()
        copy_atom_r2s = sm120_utils.sm120_get_smem_store_op(
            self.c_layout,
            elem_ty_d=self.c_dtype,
            elem_ty_acc=self.acc_dtype,
        )
        copy_atom_C = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(
                self.c_layout.is_m_major_c(),
                2,
            ),
            self.c_dtype,
        )
        tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)

        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx % self.num_threads_per_wg)
        tRS_rAcc = tiled_copy_r2s.retile(accumulators)

        rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
        tRS_rD_layout = cute.make_layout(rD_shape[:3])
        tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)

        stages_per_wg = max(self.epi_stage // self.num_warp_groups, 1)
        sc_offset_wg0 = 0
        tma_store_pipe_wg0 = cute_ext.TMAStorePipeline(
            stages=stages_per_wg,
            arv_count=self.num_threads_per_wg,
            barrier_id=4,
            tma_warp_id=0,
        )
        epi_tile_m = self.epi_tile[0]
        epi_tile_n = self.epi_tile[1]
        mma_tile_m = self.tile_shape_mnk[0] // cute.size(tRS_rAcc, mode=[1])
        mma_tile_n = self.tile_shape_mnk[1] // cute.size(tRS_rAcc, mode=[2])
        gC_cta_tile = gC_mn_tiled[(None, None), tile_coord_mnl]
        gC_epi = cute.flat_divide(gC_cta_tile, self.epi_tile)
        epi_rest_m = gC_epi.shape[2]
        epi_rest_n = gC_epi.shape[3]
        for epi_m in cutlass.range_constexpr(epi_rest_m):
            for epi_n in cutlass.range_constexpr(epi_rest_n):
                MmaMPerEpiM = epi_tile_m // mma_tile_m
                MmaNPerEpiN = epi_tile_n // mma_tile_n
                for mma_n_in_epi in cutlass.range_constexpr(MmaNPerEpiN):
                    for mma_m_in_epi in cutlass.range_constexpr(MmaMPerEpiM):
                        mma_n = (epi_n * MmaNPerEpiN) + mma_n_in_epi
                        mma_m = (epi_m * MmaMPerEpiM) + mma_m_in_epi
                        tRS_rD_slice = tRS_rD[(None, mma_m_in_epi, mma_n_in_epi)]
                        tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                        for elem_idx in cutlass.range_constexpr(
                            cute.size(tRS_rD_slice)
                        ):
                            tRS_rD_slice[elem_idx] = tRS_rAcc_slice[elem_idx]

                tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
                acc_vec = tRS_rD.load()

                if cutlass.const_expr(self.fixed_output):
                    acc_vec = acc_vec * Float32(1 / 131072)
                else:
                    acc_vec = acc_vec * (factor[0] * factor[1])
                tRS_rD_out.store(acc_vec.to(self.c_dtype))
                tma_store_pipe_wg0.acquire_sync()
                store_idx = tma_store_pipe_wg0.get_index() + sc_offset_wg0
                cute_ext.partition_and_copy(
                    tiled_copy_r2s.get_slice(tidx % self.num_threads_per_wg),
                    tRS_rD_out,
                    sC[(None, None, store_idx)],
                )
                tma_store_pipe_wg0.commit_sync()
                if warp_idx == tma_store_pipe_wg0.tma_warp_id:
                    cute_ext.tma_store(
                        sC[(None, None, store_idx)],
                        gC_epi[(None, None, epi_m, epi_n)],
                    )
                tma_store_pipe_wg0.release_advance()

        tma_store_pipe_wg0.tail()
