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


"""SM120 block-scaled ping-pong. Derived from NVIDIA CUTLASS v4.9.0
examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/
sm120_dense_block_scaled_gemm_persistent_pingpong.py.

RTX supplies static operand views, a one-CTA-per-SM raster for dense and
batched expert matrices, and the precision-specific output factors.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import cute
from cutlass._mlir.dialects import lir as cutlass_lir_ir
from cutlass.cute import experimental as cute_ext
from cutlass.cute.experimental.core import (
    consumer_release,
    consumer_try_wait,
    get_pipeline_consume_stage,
    normalize_skip_wait_token,
    pipeline_advance_iterator,
)
from cutlass.cute.experimental.math import dot_block_scaled
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from cutlass.pipeline import Agent, CooperativeGroup, PipelineOrder


def consumer_wait_with_token(pipe, state, token):
    """consumer_wait variant that accepts a skipWait token from consumer_try_wait.


    When `token` is truthy at runtime, the underlying mbarrier wait is skipped
    (the producer has already committed), allowing the MMA prefetched in the
    previous iteration to overlap with the now-non-blocking wait.
    """
    skip_wait = normalize_skip_wait_token(token)
    return cutlass_lir_ir.ConsumerWaitOp(
        pipe,
        state,
        skipWait=skip_wait,
    ).outState


class PingPongGemm:
    wait_for_pack = False
    static_registers = False
    fixed_projection_scale = False
    split_k = 1
    launch_unroll = 1
    math_unroll = 1
    prefetch_stage = True
    single_turn = False
    mma_warp_shape = (2, 2, 1)
    glu = False
    # Optional independent work on warps 9-11 after the last CTA barrier.
    # The subclass supplies (factor, side_args) and must avoid CTA collectives.
    side_warps = False
    panel_half = -1
    glu_scratch_elems = 1024
    num_mma_warps = 8
    num_warp_groups = 2
    num_threads_per_wg = 128
    tma_load_warp_id = 8
    threads_per_cta = 384
    order_depth = order_length = 2
    collect_norm = False
    defer_store_tail = False
    split_region_factors = False
    buffer_align_bytes = 1024
    acc_dtype = cutlass.Float32

    def __init__(
        self,
        problem,
        config,
        *,
        outer_factor_mode="product_kernel",
        experts=1,
        regions=None,
        dw_tile=(128, 128),
    ):
        from ._expert_cache import device_info

        reason = config.rejection(problem)
        if reason or config.mma_schedule != "pingpong":
            raise ValueError(reason or "expected ping-pong schedule")
        if outer_factor_mode not in ("product_kernel", "pair", "unit", "expert_row"):
            raise ValueError("invalid outer factor mode")
        major, minor, _, sm_count = device_info()
        if (major, minor) != (12, 0):
            raise ValueError("ping-pong is qualified for SM120 only")
        self.m, self.n, self.k = problem.m, problem.n, problem.k
        self.expert_row = outer_factor_mode == "expert_row"
        if self.expert_row:
            if config.native_operand_bits != 4 or regions is not None:
                raise ValueError("Expert row scales require NVFP4 without regional factors")
            outer_factor_mode = "unit"
        self.regional = regions is not None
        if regions is not None:
            if config.native_operand_bits != 4 or min(regions) < 1:
                raise ValueError("regional factors require positive NVFP4 region sizes")
            self.x_region, self.w_region = regions
            fragment = config.regional_scale_epilogue == "fragment_registers"
            if fragment and self.w_region % 2:
                raise ValueError("fragment pairs cannot cross weight regions")
            # Match the exact FP32 multiplication order of the RTX epilogue.
            self.product_first = fragment or all(size % 128 == 0 for size in regions)
            self.w_offset = (self.m + self.x_region - 1) // self.x_region
            outer_factor_mode = "unit"
        self.experts = experts
        if dw_tile != (128, 128) and (
            dw_tile not in ((64, 128), (64, 64))
            or (self.glu and self.split_k == 1)
            or self.regional
            or self.expert_row
            or experts != 1
            or outer_factor_mode != "pair"
            or config.native_operand_bits != 4
            or config.tile_k != 128
            or config.grid_swizzle != 1
        ):
            raise ValueError("Small output tiles require dense NVFP4 K128 dW")
        self.tiles_m, self.tiles_n = self.m // dw_tile[0], self.n // dw_tile[1]
        self.count = self.tiles_m * self.tiles_n * experts * self.split_k
        self.blocks = min(self.count, sm_count)
        self.raster_m = config.raster == "m"
        self.swizzle = config.grid_swizzle
        self.sf_vec_size = config.scale_vector_size
        self.row_scales = config.scale_layout == "row_major"
        self.mx = self.sf_vec_size == 32
        self.outer_factor_mode = "unit" if self.mx else outer_factor_mode
        self.tile_shape_mnk = (*dw_tile, config.tile_k)
        self.epi_tile = (64, 32)
        self.epi_stage = config.epilogue_stages
        self.ab_stage = config.stages
        self.load_register_requirement = config.producer_registers
        self.mma_register_requirement = config.consumer_registers

    @cute.jit
    def coord(self, tile):
        per = self.tiles_m * self.tiles_n
        local, expert = tile % per, tile // per
        if cutlass.const_expr(self.raster_m):
            row, col = local % self.tiles_m, local // self.tiles_m
        else:
            row = (local // self.swizzle) % self.tiles_m
            col = (
                local // (self.tiles_m * self.swizzle) * self.swizzle
                + local % self.swizzle
            )
        return (row, col, expert)

    def _setup_attributes(self):
        op = cute.nvgpu.warp.MmaMXF8Op if self.mx else cute.nvgpu.warp.MmaMXF4NVF4Op
        mma_op = op(self.a_dtype, self.acc_dtype, self.sf_dtype)
        atom_layout = cute.make_layout(self.mma_warp_shape)
        permutation_mnk = sm120_utils.get_permutation_mnk(
            self.tile_shape_mnk, self.sf_vec_size, self.mx
        )
        self.tiled_mma = cute.make_tiled_mma(
            mma_op,
            atom_layout,
            permutation_mnk=permutation_mnk,
        )

        (
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
        ) = self._make_smem_layouts(
            self.tile_shape_mnk,
            self.epi_tile,
            self.a_dtype,
            self.a_layout,
            self.b_dtype,
            self.b_layout,
            self.ab_stage,
            self.c_dtype,
            self.c_layout,
            self.epi_stage,
            self.sf_vec_size,
            self.tiled_mma,
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        c: cute.Tensor,
        factor,
        stream: cuda.CUstream,
    ):

        a = cute.make_tensor(
            a.iterator,
            cute.make_layout(
                (self.m, self.k, self.experts), stride=(self.k, 1, self.m * self.k)
            ),
        )
        b = cute.make_tensor(
            b.iterator,
            cute.make_layout(
                (self.n, self.k, self.experts), stride=(self.k, 1, self.n * self.k)
            ),
        )
        width = self.n // 2 if cutlass.const_expr(self.glu) else self.n
        if cutlass.const_expr(self.panel_half >= 0):
            width = 64
        c = cute.make_tensor(
            c.iterator,
            cute.make_layout(
                (self.m, width, self.experts), stride=(width, 1, self.m * width)
            ),
        )
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = (
            cutlass.BFloat16 if cutlass.const_expr(self.glu) else c.element_type
        )
        self.sf_dtype = sfa.element_type

        self.a_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(a)
        self.b_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(b)
        self.c_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(c)

        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type mismatch: {self.a_dtype} != {self.b_dtype}")

        self._setup_attributes()
        if cutlass.const_expr(self.glu):
            self._setup_groups()

        self.sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
            a.shape, self.sf_vec_size
        )
        sfa_tensor = cute.make_tensor(sfa.iterator, self.sfa_layout)
        self.sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            b.shape, self.sf_vec_size
        )
        sfb_tensor = cute.make_tensor(sfb.iterator, self.sfb_layout)
        self.kernel(
            a,
            b,
            sfa_tensor,
            sfb_tensor,
            c,
            factor,
            self.tiled_mma,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
        ).launch(
            grid=[self.blocks, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            max_number_threads=[self.threads_per_cta, 1, 1],
            use_pdl=self.wait_for_pack,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def copy_scales(self, src, dst, rows: cutlass.Constexpr, idx, expert, kt, stage):
        # Each lane moves one K128 scale tuple for each of four rows.
        # A producer warp scatters these directly into the MMA layout.
        for i in cutlass.range_constexpr(4):
            row = cute.arch.lane_idx() + i * 32
            offset = (cutlass.Int64(expert) * rows + idx * 128 + row) * (
                self.k // 32
            ) + kt * 4
            nvvm.cp_async_shared_global(
                dst.iterator + dst.layout((row, 0, stage)),
                src.iterator + offset,
                4,
                "ca",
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
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)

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
        if cutlass.const_expr(self.glu):
            partials = cute_ext.allocate(
                cutlass.Float32,
                cutlass.AddressSpace.smem,
                cute.make_layout(self.glu_scratch_elems),
                alignment=16,
            )
        else:
            sC = cute_ext.allocate(
                self.c_dtype,
                cutlass.AddressSpace.smem,
                epi_smem_layout_staged,
                alignment=self.buffer_align_bytes,
            )

        order_mbar_buf = cute_ext.allocate(
            cutlass.Int64,
            cutlass.AddressSpace.smem,
            cute.make_layout(self.order_depth * self.order_length),
            alignment=8,
        )

        mainloop_pipe = cute_ext.TMAToAsyncPipeline.create(
            num_stages=self.ab_stage,
            consumer=cute_ext.OperationTypeEnum.LD_SHARED,
            consumer_release_threads_per_cta=self.num_threads_per_wg,
        )

        # Separate mainloop and epilogue turns allow one group to store while its partner computes.
        math_wg_order_barrier = PipelineOrder.create(
            barrier_storage=order_mbar_buf.iterator,
            depth=self.order_depth,
            length=self.order_length,
            group_id=warp_group_idx,
            producer_group=CooperativeGroup(Agent.Thread, self.num_threads_per_wg),
            defer_sync=True,
        )

        cute.arch.mbarrier_init_fence()

        tiler_mk = (self.tile_shape_mnk[0], self.tile_shape_mnk[2])
        tiler_nk = (self.tile_shape_mnk[1], self.tile_shape_mnk[2])

        gA = cute.zipped_divide(mA, tiler_mk)
        gB = cute.zipped_divide(mB, tiler_nk)
        # Even for a half tile the producer transfers the complete
        # native 128-row scale block. No repacking or K reduction.
        gSFA = cute.zipped_divide(mSFA, (128, self.tile_shape_mnk[2]))
        gSFB = cute.zipped_divide(mSFB, (128, self.tile_shape_mnk[2]))

        k_tile_cnt = gA.shape[1][1] // self.split_k

        tiler_mn = (self.tile_shape_mnk[0], self.tile_shape_mnk[1])
        if cutlass.const_expr(not self.glu):
            gC_mn_tiled = cute.zipped_divide(mC_mnl, tiler_mn)

        thr_mma = tiled_mma.get_slice(tidx % self.num_threads_per_wg)

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)

        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])

        aview = sSFA
        bview = sSFB
        if cutlass.const_expr(self.tile_shape_mnk[0] == 64):
            aview = cute.local_tile(sSFA, (64, self.tile_shape_mnk[2]), (0, 0, None))
        if cutlass.const_expr(self.tile_shape_mnk[1] == 64):
            bview = cute.local_tile(sSFB, (64, self.tile_shape_mnk[2]), (0, 0, None))
        tCrSFA = sm120_utils.partition_fragment_SFA(
            aview[None, None, 0], thr_mma, tidx % self.num_threads_per_wg
        )
        tCrSFB = sm120_utils.partition_fragment_SFB(
            bview[None, None, 0], thr_mma, tidx % self.num_threads_per_wg
        )

        if cutlass.const_expr(self.glu or self.regional or self.expert_row):
            coords = thr_mma.partition_C(cute.make_identity_tensor(self.tile_shape_mnk[:2]))
        if cutlass.const_expr(self.glu):
            acc_shape = coords.shape
        else:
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

        # One producer visits every tile. Each math group skips its partner.
        tile = cute.arch.block_idx()[0]

        # Only setup may overlap the pack. No input or factor loads before this wait.
        if cutlass.const_expr(self.wait_for_pack):
            nvvm.griddepcontrol("wait")
        cute.arch.sync_threads()

        if cutlass.const_expr(self.side_warps):
            factor, side_args = factor
        if cutlass.const_expr(self.collect_norm):
            factor, norm_partials = factor

        if warp_idx >= self.tma_load_warp_id:
            if cutlass.const_expr(not self.static_registers):
                cute.arch.setmaxregister_decrease(self.load_register_requirement)

            if warp_idx == self.tma_load_warp_id:
                while tile < self.count:
                    tile_coord_mnl = self.coord(tile)
                    cta_m, cta_n, cta_l = (
                        tile_coord_mnl[0],
                        tile_coord_mnl[1],
                        tile_coord_mnl[2],
                    )
                    # Split dW maps the third output coordinate to a K range.
                    # Both quantized inputs and their scales keep full strides.
                    if cutlass.const_expr(self.split_k > 1):
                        first_k = cta_l * k_tile_cnt
                        cta_l = 0
                    gA_tile = gA[(None, None), (cta_m, None, cta_l)]
                    if cutlass.const_expr(self.panel_half >= 0):
                        cta_n = self.panel_half
                    gB_tile = gB[(None, None), (cta_n, None, cta_l)]
                    gSFA_tile = gSFA[
                        (None, None),
                        (cta_m // (128 // self.tile_shape_mnk[0]), None, cta_l),
                    ]
                    gSFB_tile = gSFB[
                        (None, None),
                        (cta_n // (128 // self.tile_shape_mnk[1]), None, cta_l),
                    ]

                    for step in range(0, k_tile_cnt, 1, unroll=self.launch_unroll):
                        k_tile = step
                        if cutlass.const_expr(self.split_k > 1):
                            k_tile = first_k + step
                        producer_stage_token, stage_idx = (
                            mainloop_pipe.producer_acquire_and_get_stage()
                        )
                        mbar = cute_ext.get_mbarrier(producer_stage_token)
                        if cutlass.const_expr(self.row_scales):
                            cute.arch.sync_warp()
                            self.copy_scales(
                                mSFA, sSFA, self.m, cta_m, cta_l, k_tile, stage_idx
                            )
                            self.copy_scales(
                                mSFB, sSFB, self.n, cta_n, cta_l, k_tile, stage_idx
                            )
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(0)
                            # Join the producer lanes before the elected thread
                            # signals readiness through the A/B pipeline.
                            cute.arch.sync_warp()

                        cute_ext.tma_load(
                            gA_tile[(None, None, k_tile)],
                            sA[(None, None, stage_idx)],
                            mbar,
                            update_expect_tx=True,
                        )
                        cute_ext.tma_load(
                            gB_tile[(None, None, k_tile)],
                            sB[(None, None, stage_idx)],
                            mbar,
                            update_expect_tx=True,
                        )
                        if cutlass.const_expr(not self.row_scales):
                            cute_ext.tma_load(
                                gSFA_tile[(None, None, k_tile)],
                                sSFA[(None, None, stage_idx)],
                                mbar,
                                internal_type=cutlass.Int16,
                                update_expect_tx=True,
                            )
                            cute_ext.tma_load(
                                gSFB_tile[(None, None, k_tile)],
                                sSFB[(None, None, stage_idx)],
                                mbar,
                                internal_type=cutlass.Int16,
                                update_expect_tx=True,
                            )
                        mainloop_pipe.producer_commit_and_advance()

                    tile += self.blocks

                mainloop_pipe.producer_tail()
            elif cutlass.const_expr(self.side_warps):
                self.side_task(warp_idx - self.tma_load_warp_id - 1, side_args)

        elif warp_idx < self.tma_load_warp_id:
            if cutlass.const_expr(not self.static_registers):
                cute.arch.setmaxregister_increase(self.mma_register_requirement)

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

            if cutlass.const_expr(not self.glu):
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
                tiled_copy_r2s = cute.make_tiled_copy_S(
                    copy_atom_r2s, tiled_copy_C_Atom
                )

                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx % self.num_threads_per_wg)
                tRS_rAcc = tiled_copy_r2s.retile(accumulators)

                rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
                tRS_rD_layout = cute.make_layout(rD_shape[:3])
                tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)

                # Each consumer has two independent stores in flight.
                stages_per_wg = max(self.epi_stage // self.num_warp_groups, 1)
                sc_offset_wg0 = 0
                sc_offset_wg1 = (
                    stages_per_wg if self.epi_stage >= self.num_warp_groups else 0
                )
                tma_store_pipe_wg0 = cute_ext.TMAStorePipeline(
                    stages=stages_per_wg,
                    arv_count=self.num_threads_per_wg,
                    barrier_id=4,
                    tma_warp_id=0,
                )
                tma_store_pipe_wg1 = cute_ext.TMAStorePipeline(
                    stages=stages_per_wg,
                    arv_count=self.num_threads_per_wg,
                    barrier_id=5,
                    tma_warp_id=self.num_mma_warps // self.num_warp_groups,  # 4
                )

                epi_tile_m = self.epi_tile[0]
                epi_tile_n = self.epi_tile[1]
                mma_tile_m = self.tile_shape_mnk[0] // cute.size(tRS_rAcc, mode=[1])
                mma_tile_n = self.tile_shape_mnk[1] // cute.size(tRS_rAcc, mode=[2])

            math_wg_order_state = math_wg_order_barrier.state
            consumer_state = mainloop_pipe.consumer_state
            raw_pipe = mainloop_pipe.raw_pipeline

            # Advance WG1 by a full reduction so its first wait targets tile 1.
            if warp_group_idx == 1:
                tile += self.blocks
                for _i in cutlass.range(k_tile_cnt, unroll=1):
                    consumer_state = pipeline_advance_iterator(raw_pipe, consumer_state)

            while tile < self.count:
                tile_coord_mnl = self.coord(tile)
                if cutlass.const_expr(not self.glu):
                    gC_cta_tile = gC_mn_tiled[(None, None), tile_coord_mnl]
                    gC_epi = cute.flat_divide(gC_cta_tile, self.epi_tile)
                    epi_rest_m = gC_epi.shape[2]
                    epi_rest_n = gC_epi.shape[3]

                # Rows 64..127 are eight E4M3 bytes after rows 0..63
                # in each (32,4):(16,4) block. Pick the half anew on
                # each persistent iteration, retaining the stage stride.
                if cutlass.const_expr(self.tile_shape_mnk[0] == 64):
                    tCsSFA_copy_view = thr_copy_SFA.partition_S(
                        cute.make_tensor(
                            aview.iterator + (tile_coord_mnl[0] % 2) * 8, aview.layout
                        )
                    )
                else:
                    tCsSFA_copy_view = thr_copy_SFA.partition_S(aview)
                if cutlass.const_expr(self.tile_shape_mnk[1] == 64):
                    half = tile_coord_mnl[1] % 2
                    if cutlass.const_expr(self.panel_half >= 0):
                        half = self.panel_half
                    tCsSFB_copy_view = thr_copy_SFB.partition_S(
                        cute.make_tensor(
                            bview.iterator + half * 8, bview.layout
                        )
                    )
                else:
                    tCsSFB_copy_view = thr_copy_SFB.partition_S(bview)
                accumulators.fill(0.0)

                if cutlass.const_expr(not self.single_turn):
                    math_wg_order_barrier.wait(math_wg_order_state)

                peek_ab_full = consumer_try_wait(raw_pipe, consumer_state)
                consumer_state = consumer_wait_with_token(
                    raw_pipe, consumer_state, peek_ab_full
                )
                _, stage_idx = get_pipeline_consume_stage(raw_pipe, consumer_state)

                tCsA_p = tCsA_copy_view[None, None, None, stage_idx]
                tCsB_p = tCsB_copy_view[None, None, None, stage_idx]
                tCsSFA_stage = tCsSFA_copy_view[None, None, None, stage_idx]
                tCsSFB_stage = tCsSFB_copy_view[None, None, None, stage_idx]
                tCsSFA_f = cute.filter_zeros(tCsSFA_stage)
                tCsSFB_f = cute.filter_zeros(tCsSFB_stage)
                tCrSFA_f = cute.filter_zeros(tCrSFA_copy_view)
                tCrSFB_f = cute.filter_zeros(tCrSFB_copy_view)

                cute.copy(
                    smem_tiled_copy_A,
                    tCsA_p[None, None, 0],
                    tCrA_copy_view[None, None, 0],
                )
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, None, 0],
                    tCrB_copy_view[None, None, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFA,
                    tCsSFA_f[None, None, 0],
                    tCrSFA_f[None, None, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFB,
                    tCsSFB_f[None, None, 0],
                    tCrSFB_f[None, None, 0],
                )

                # Prefetch the next stage before the last MMA, then drain the final stage separately.
                for k_tile in range(0, k_tile_cnt - 1, 1, unroll=self.math_unroll):
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_next = (
                            0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1
                        )

                        # All fragments of the current stage are now in registers.
                        # Allow the last MMA to cover a slow producer before waiting.
                        if cutlass.const_expr(not self.prefetch_stage and k_block_idx == num_k_blocks - 1):
                            dot_block_scaled(
                                mma_atom,
                                tCrA[None, None, k_block_idx],
                                tCrSFA[None, None, k_block_idx],
                                tCrB[None, None, k_block_idx],
                                tCrSFB[None, None, k_block_idx],
                                accumulators,
                            )
                        if k_block_idx == num_k_blocks - 1:
                            consumer_release(raw_pipe, consumer_state)
                            consumer_state = pipeline_advance_iterator(
                                raw_pipe, consumer_state
                            )

                            peek_ab_full = consumer_try_wait(raw_pipe, consumer_state)
                            consumer_state = consumer_wait_with_token(
                                raw_pipe, consumer_state, peek_ab_full
                            )
                            _, stage_idx = get_pipeline_consume_stage(
                                raw_pipe, consumer_state
                            )
                            tCsA_p = tCsA_copy_view[None, None, None, stage_idx]
                            tCsB_p = tCsB_copy_view[None, None, None, stage_idx]
                            tCsSFA_stage = tCsSFA_copy_view[None, None, None, stage_idx]
                            tCsSFB_stage = tCsSFB_copy_view[None, None, None, stage_idx]
                            tCsSFA_f = cute.filter_zeros(tCsSFA_stage)
                            tCsSFB_f = cute.filter_zeros(tCsSFB_stage)

                        cute.copy(
                            smem_tiled_copy_A,
                            tCsA_p[None, None, k_block_next],
                            tCrA_copy_view[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_B,
                            tCsB_p[None, None, k_block_next],
                            tCrB_copy_view[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_SFA,
                            tCsSFA_f[None, None, k_block_next],
                            tCrSFA_f[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_SFB,
                            tCsSFB_f[None, None, k_block_next],
                            tCrSFB_f[None, None, k_block_next],
                        )

                        if cutlass.const_expr(self.prefetch_stage or k_block_idx != num_k_blocks - 1):
                            dot_block_scaled(
                                mma_atom,
                                tCrA[None, None, k_block_idx],
                                tCrSFA[None, None, k_block_idx],
                                tCrB[None, None, k_block_idx],
                                tCrSFB[None, None, k_block_idx],
                                accumulators,
                            )

                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    k_block_next = (
                        0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1
                    )

                    if k_block_idx == num_k_blocks - 1:
                        consumer_release(raw_pipe, consumer_state)
                        consumer_state = pipeline_advance_iterator(
                            raw_pipe, consumer_state
                        )

                    if k_block_next > 0:
                        cute.copy(
                            smem_tiled_copy_A,
                            tCsA_p[None, None, k_block_next],
                            tCrA_copy_view[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_B,
                            tCsB_p[None, None, k_block_next],
                            tCrB_copy_view[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_SFA,
                            tCsSFA_f[None, None, k_block_next],
                            tCrSFA_f[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_SFB,
                            tCsSFB_f[None, None, k_block_next],
                            tCrSFB_f[None, None, k_block_next],
                        )

                    dot_block_scaled(
                        mma_atom,
                        tCrA[None, None, k_block_idx],
                        tCrSFA[None, None, k_block_idx],
                        tCrB[None, None, k_block_idx],
                        tCrSFB[None, None, k_block_idx],
                        accumulators,
                    )

                if cutlass.const_expr(not self.single_turn):
                    math_wg_order_state = math_wg_order_barrier.arrive(math_wg_order_state)
                if cutlass.const_expr(self.order_depth == 2):
                    math_wg_order_barrier.wait(math_wg_order_state)

                for _i in cutlass.range(k_tile_cnt, unroll=1):
                    consumer_state = pipeline_advance_iterator(raw_pipe, consumer_state)

                if cutlass.const_expr(self.glu):
                    self.store_glu(
                        accumulators,
                        coords,
                        mC_mnl,
                        factor,
                        tile_coord_mnl,
                        warp_group_idx,
                        partials,
                    )
                else:
                    if cutlass.const_expr(self.expert_row):
                        # Each packed activation row supplies G_x * G_w. Apply it
                        # after the complete K reduction, before the BF16 store.
                        base = tile_coord_mnl[2] * self.m + tile_coord_mnl[0] * 128
                        for i in cutlass.range_constexpr(cute.size(accumulators)):
                            accumulators[i] = accumulators[i] * factor[base + coords[i][0]]
                    if cutlass.const_expr(self.regional):
                        # Partition *logical* positions just like C, before retile.
                        # Region boundaries may cut across tiles or accumulator pairs.
                        for i in cutlass.range_constexpr(cute.size(accumulators)):
                            row = tile_coord_mnl[0] * 128 + coords[i][0]
                            col = tile_coord_mnl[1] * 128 + coords[i][1]
                            if cutlass.const_expr(self.split_region_factors):
                                sx = factor[0][row // self.x_region]
                                sw = factor[1][col // self.w_region]
                            else:
                                sx = factor[row // self.x_region]
                                sw = factor[self.w_offset + col // self.w_region]
                            if cutlass.const_expr(self.product_first):
                                accumulators[i] = accumulators[i] * (sx * sw)
                            else:
                                accumulators[i] = (accumulators[i] * sx) * sw
                    if cutlass.const_expr(self.collect_norm):
                        sums = cute.make_rmem_tensor(4, cutlass.Float32)
                        sums.fill(0.0)
                    for epi_m in cutlass.range_constexpr(epi_rest_m):
                        for epi_n in cutlass.range_constexpr(epi_rest_n):
                            MmaMPerEpiM = epi_tile_m // mma_tile_m
                            MmaNPerEpiN = epi_tile_n // mma_tile_n
                            for mma_n_in_epi in cutlass.range_constexpr(MmaNPerEpiN):
                                for mma_m_in_epi in cutlass.range_constexpr(
                                    MmaMPerEpiM
                                ):
                                    mma_n = (epi_n * MmaNPerEpiN) + mma_n_in_epi
                                    mma_m = (epi_m * MmaMPerEpiM) + mma_m_in_epi
                                    tRS_rD_slice = tRS_rD[
                                        (None, mma_m_in_epi, mma_n_in_epi)
                                    ]
                                    tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                                    for elem_idx in cutlass.range_constexpr(
                                        cute.size(tRS_rD_slice)
                                    ):
                                        tRS_rD_slice[elem_idx] = tRS_rAcc_slice[
                                            elem_idx
                                        ]

                            tRS_rD_out = cute.make_rmem_tensor(
                                tRS_rD_layout.shape, self.c_dtype
                            )
                            acc_vec = tRS_rD.load()
                            if cutlass.const_expr(self.fixed_projection_scale):
                                acc_vec = acc_vec * cutlass.Float32(1 / 131072)
                            elif cutlass.const_expr(self.outer_factor_mode != "unit"):
                                scale = factor[0]
                                if cutlass.const_expr(self.outer_factor_mode == "pair"):
                                    scale = nvvm.inline_ptx_hl(
                                        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
                                        write_only_types=[cutlass.Float32],
                                        read_only_args=[scale, factor[1]],
                                    )
                                acc_vec = acc_vec * scale
                            tRS_rD_out.store(acc_vec.to(self.c_dtype))
                            if cutlass.const_expr(self.collect_norm):
                                for j in cutlass.range_constexpr(cute.size(tRS_rD_out)):
                                    val = cutlass.Float32(tRS_rD_out[j])
                                    sums[j % 4] += val * val

                            if warp_group_idx == 0:
                                tma_store_pipe_wg0.acquire_sync()
                                store_idx = (
                                    tma_store_pipe_wg0.get_index() + sc_offset_wg0
                                )
                                cute_ext.partition_and_copy(
                                    tiled_copy_r2s.get_slice(
                                        tidx % self.num_threads_per_wg
                                    ),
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
                            else:
                                tma_store_pipe_wg1.acquire_sync()
                                store_idx = (
                                    tma_store_pipe_wg1.get_index() + sc_offset_wg1
                                )
                                cute_ext.partition_and_copy(
                                    tiled_copy_r2s.get_slice(
                                        tidx % self.num_threads_per_wg
                                    ),
                                    tRS_rD_out,
                                    sC[(None, None, store_idx)],
                                )
                                tma_store_pipe_wg1.commit_sync()
                                if warp_idx == tma_store_pipe_wg1.tma_warp_id:
                                    cute_ext.tma_store(
                                        sC[(None, None, store_idx)],
                                        gC_epi[(None, None, epi_m, epi_n)],
                                    )
                                tma_store_pipe_wg1.release_advance()

                    if cutlass.const_expr(self.collect_norm):
                        energy = sums[0] + sums[1] + sums[2] + sums[3]
                        for j in cutlass.range_constexpr(5):
                            energy += cute.arch.shuffle_sync_bfly(energy, 16 >> j)
                        if cute.arch.lane_idx() == 0:
                            norm_partials[4 * tile + tidx % 128 // 32] = energy
                    if cutlass.const_expr(not self.defer_store_tail):
                        if warp_group_idx == 0:
                            tma_store_pipe_wg0.tail()
                        else:
                            tma_store_pipe_wg1.tail()

                if cutlass.const_expr(self.order_depth == 2):
                    math_wg_order_state = math_wg_order_barrier.arrive(math_wg_order_state)

                # No extra barrier arrival on exit. For odd counts WG0 may still need its last turn.
                tile += 2 * self.blocks

            if cutlass.const_expr(not self.glu):
                if warp_group_idx == 0:
                    tma_store_pipe_wg0.tail()
                else:
                    tma_store_pipe_wg1.tail()

    @staticmethod
    def _make_smem_layouts(
        tile_shape_mnk,
        epi_tile,
        a_dtype,
        a_layout,
        b_dtype,
        b_layout,
        ab_stage,
        c_dtype,
        c_layout,
        epi_stage,
        sf_vec_size,
        tiled_mma,
    ):
        a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        a_is_k_major = a_layout.is_k_major_a()
        b_is_k_major = b_layout.is_k_major_b()
        a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]

        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(a_layout, a_dtype, a_major_mode_size),
            a_dtype,
        )
        a_smem_layout_staged = cute.tile_to_shape(
            a_smem_layout_atom,
            cute.append(a_smem_shape, ab_stage),
            order=(0, 1, 2) if a_is_k_major else (1, 0, 2),
        )

        b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(b_layout, b_dtype, b_major_mode_size),
            b_dtype,
        )
        b_smem_layout_staged = cute.tile_to_shape(
            b_smem_layout_atom,
            cute.append(b_smem_shape, ab_stage),
            order=(0, 1, 2) if b_is_k_major else (1, 0, 2),
        )

        sfa_smem_layout_staged = blockscaled_utils.sm120_make_smem_layout_sfa(
            tiled_mma,
            (128, 128, tile_shape_mnk[2]),
            sf_vec_size,
            ab_stage,
        )
        sfb_smem_layout_staged = blockscaled_utils.sm120_make_smem_layout_sfb(
            tiled_mma,
            (128, 128, tile_shape_mnk[2]),
            sf_vec_size,
            ab_stage,
        )

        c_smem_shape = epi_tile
        c_major_mode_size = epi_tile[1] if c_layout.is_n_major_c() else epi_tile[0]
        c_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(c_layout, c_dtype, c_major_mode_size),
            c_dtype,
        )
        epi_smem_layout_staged = cute.tile_to_shape(
            c_smem_layout_atom,
            cute.append(c_smem_shape, epi_stage),
            order=(1, 0, 2) if c_layout.is_m_major_c() else (0, 1, 2),
        )

        return (
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            epi_smem_layout_staged,
        )


class HandoffProjectionGemm(PingPongGemm):
    """One 128×128 tile per CTA, with a single group of eight math warps.

    Warp 8 feeds the K128 ring. All 256 math threads consume every stage
    and share two 64×64 output slots. A second group would be idle.
    """

    wait_for_pack = True
    mma_warp_shape = (4, 2, 1)
    num_warp_groups = 1
    num_threads_per_wg = 256
    defer_store_tail = True
    order_depth = 1

    def __init__(self, problem, config, stages):
        super().__init__(problem, config, outer_factor_mode="pair")
        if self.count != self.blocks or self.k != 512 or config.tile_k != 128 or stages not in (3, 4):
            raise ValueError("Expected a single wave of K512 projection tiles")
        self.ab_stage = stages
        self.epi_tile = (64, 64)
        self.epi_stage = 2


class WidePanelGemm(PingPongGemm):
    """Grouped H128 down or dX, two 64x64 stores per group in flight."""

    defer_store_tail = True
    order_depth = 1

    def __init__(self, problem, config, *, outer_factor_mode, experts):
        if (
            experts < 1
            or (outer_factor_mode, problem.k) not in (("pair", 128), ("expert_row", 256))
            or config.native_operand_bits != 4
            or config.tile_k != 128
            or config.epilogue_stages != 4
        ):
            raise ValueError("Wide panels require H128 NVFP4 experts with K128 tiles")
        super().__init__(problem, config, outer_factor_mode=outer_factor_mode, experts=experts)
        # Drop one 18 KiB input stage for the extra 16 KiB output ring.
        # Keep separate slots 0,1 and 2,3 and drain both groups at exit.
        self.ab_stage = 3
        self.epi_tile = (64, 64)


class WideProjectionGemm(PingPongGemm):
    """One 64x64 store stage per math group, with independent issue."""

    defer_store_tail = True
    order_depth = 1

    def __init__(self, problem, config, *, outer_factor_mode, experts):
        if (
            experts != 1
            or outer_factor_mode != "pair"
            or config.native_operand_bits != 4
            or config.tile_k != 256
            or config.epilogue_stages != 4
        ):
            raise ValueError("Wide stores require a dense NVFP4 K256 projection")
        super().__init__(problem, config, outer_factor_mode=outer_factor_mode)
        # Each group owns a disjoint half of the original C allocation.
        # Its acquire waits for the prior TMA read before any reuse.
        self.epi_tile = (64, 64)
        self.epi_stage = 2
