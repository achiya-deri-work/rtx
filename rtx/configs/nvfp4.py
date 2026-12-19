"""Architecture-independent configuration for RTX NVFP4 kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .mxfp8 import MXFP8GemmConfig
from ..kernels.mxfp8 import (
    SM120_GEMM_RUNTIME_SMEM_RESERVE_BYTES,
    SM120_SMEM_CAPACITY_BYTES,
)


NVFP4_SF_VEC_SIZE = 16
# SM120 native loads require each packed FP4 row to retain 16-byte alignment.
# Since two E2M1 values share one byte, physical K must be a multiple of 32.
# A 16-value-aligned standalone encoding can otherwise give alternate rows an
# eight-byte offset. Keep public logical K while aligning native GEMM storage.
NVFP4_STORAGE_K_ALIGNMENT = 2 * NVFP4_SF_VEC_SIZE


def nvfp4_storage_k(k: int) -> int:
    return (
        (k + NVFP4_STORAGE_K_ALIGNMENT - 1)
        // NVFP4_STORAGE_K_ALIGNMENT
        * NVFP4_STORAGE_K_ALIGNMENT
    )


@dataclass(frozen=True, slots=True)
class NVFP4QuantConfig:
    """BF16-to-NVFP4 quantization policy and independently compilable schedule.

    ``block_scale_selection`` is an explicit numerical policy, not a schedule
    autotuning coordinate. ``amax`` preserves the original rounding contract;
    ``mse5`` searches five E4M3 scales; ``lsq1`` tries one least-squares update;
    ``four_over_six`` compares native E4M3 scales targeting amax/6 and amax/4.
    All candidates use the unchanged FP32 outer scale and clamp stored E4M3
    scales to [2**-6, 448]. Thus the amax/4 candidate may saturate at 448;
    no extra outer-scale headroom is implied by ``four_over_six``. Select
    outer ``exact_four_over_six`` separately to reserve that headroom.
    Adaptive policies keep the amax candidate unless reconstructed block SSE
    improves. This is not a guarantee of smaller GEMM error or better training.
    ``packed_store_bits`` chooses byte stores or aligned 32-bit stores of
    identical encoded bytes; 32-bit stores require at least eight values/lane.
    """

    values_per_lane: int = 2
    load_bits: int = 32
    reduction: Literal["shuffle", "redux"] = "redux"
    quant_math: Literal["fp32"] = "fp32"
    num_warps: int = 8
    persistent_waves: int = 4
    maxrregcount: int = 128
    scale_reciprocal: Literal["direct", "e4m3_lut", "rcp_approx"] = "direct"
    scale_compute: Literal["redundant", "leader_broadcast"] = "redundant"
    scale_layout: Literal["row_major", "mma128"] = "row_major"
    block_scale_selection: Literal["amax", "mse5", "lsq1", "four_over_six"] = "amax"
    adaptive_reuse_packed: bool = False
    packed_store_bits: Literal[8, 32] = 8
    adaptive_decode: Literal["lut", "native"] = "lut"

    @property
    def threads_per_scale(self) -> int:
        return NVFP4_SF_VEC_SIZE // self.values_per_lane

    @property
    def blocks_per_warp(self) -> int:
        return 32 // self.threads_per_scale

    def rejection(self, rows: int, k: int) -> str | None:
        if rows <= 0 or k <= 0:
            return "rows and K must be positive"
        if self.values_per_lane not in (2, 4, 8, 16):
            return (
                "values_per_lane must be 2, 4, 8, or 16 so each lane owns "
                "whole packed FP4 bytes"
            )
        if self.load_bits not in (16, 32, 64, 128):
            return "load_bits must be one of 16, 32, 64, 128"
        if self.load_bits > self.values_per_lane * 16:
            return "load width exceeds the BF16 values owned by one lane"
        if (self.values_per_lane * 16) % self.load_bits:
            return "values_per_lane must contain whole vector loads"
        if self.reduction not in ("shuffle", "redux"):
            return "reduction must be shuffle or redux"
        if self.quant_math != "fp32":
            return "only the implemented FP32 NVFP4 quantization path is legal"
        if self.block_scale_selection not in ("amax", "mse5", "lsq1", "four_over_six"):
            return "block_scale_selection must be amax, mse5, lsq1, or four_over_six"
        if self.block_scale_selection != "amax" and self.scale_reciprocal != "direct":
            return "adaptive block scaling requires the direct FP32 reciprocal"
        if type(self.adaptive_reuse_packed) is not bool:
            return "adaptive_reuse_packed must be boolean"
        if self.packed_store_bits not in (8, 32):
            return "packed_store_bits must be 8 or 32"
        if self.packed_store_bits > self.values_per_lane * 4:
            return "packed store width exceeds one lane's FP4 bytes"
        if self.adaptive_decode not in ("lut", "native"):
            return "adaptive_decode must be lut or native"
        if self.block_scale_selection == "amax" and self.adaptive_decode != "lut":
            return "adaptive_decode is inactive for amax block scaling"
        if self.scale_reciprocal not in ("direct", "e4m3_lut", "rcp_approx"):
            return "scale_reciprocal must be direct, e4m3_lut, or rcp_approx"
        if self.scale_compute not in ("redundant", "leader_broadcast"):
            return "scale_compute must be redundant or leader_broadcast"
        if self.scale_layout not in ("row_major", "mma128"):
            return "scale_layout must be row_major or mma128"
        if self.scale_layout == "mma128" and (rows % 128 or k % 128):
            return "mma128 NVFP4 scales require rows and K divisible by 128"
        if self.num_warps not in (4, 8, 16):
            return "num_warps must be one of 4, 8, 16"
        if self.persistent_waves not in (1, 2, 3, 4, 6, 8):
            return "persistent_waves must be one of 1, 2, 3, 4, 6, 8"
        return None


@dataclass(frozen=True, slots=True)
class NVFP4Problem:
    """A flattened ``[M,K] @ [N,K].T -> [M,N]`` NVFP4 problem."""

    m: int
    n: int
    k: int

    def validate(self) -> None:
        if min(self.m, self.n, self.k) <= 0:
            raise ValueError(f"M, N and K must be positive, got {self}")

    @property
    def storage_k(self) -> int:
        """Smallest native 16-byte-row-aligned packed reduction extent."""

        return nvfp4_storage_k(self.k)


@dataclass(frozen=True, slots=True)
class NVFP4ScaleConfig:
    """Numerical policy for NVFP4 outer FP32 scaling.

    Kernel schedules live in :class:`NVFP4DynamicConfig`.  Keeping the scale
    policy separate makes every public field effective for every retained
    NVFP4 implementation and avoids exposing controls from the retired fused
    forward experiment.

    ``exact`` uses amax/(6*448); ``power2`` rounds that factor upward to a
    power of two. ``exact_four_over_six`` explicitly uses amax/(6*256),
    reserving headroom for native amax/4 block scales up to 384. It does not
    select a block policy: pairing it with ``amax`` is a same-outer control.
    All modes use FP32 factors and return 1 for a zero maximum.
    """

    tensor_scale_mode: Literal["power2", "exact", "exact_four_over_six"] = "power2"
    amax_history_len: Literal[1, 4, 16, 64] = 16
    amax_history_algo: Literal["most_recent", "window_max"] = "window_max"

    def __post_init__(self) -> None:
        if self.tensor_scale_mode not in ("power2", "exact", "exact_four_over_six"):
            raise ValueError("tensor_scale_mode must be power2, exact, or exact_four_over_six")
        if self.amax_history_len not in (1, 4, 16, 64):
            raise ValueError("amax_history_len must be 1, 4, 16, or 64")
        if self.amax_history_algo not in ("most_recent", "window_max"):
            raise ValueError(
                "amax_history_algo must be most_recent or window_max"
            )


@dataclass(frozen=True, slots=True)
class NVFP4GemmConfig(MXFP8GemmConfig):
    """Prequantized SM120 NVFP4 GEMM schedule.

    The transport and epilogue controls intentionally match MXFP8 so the
    portable autotuner can compare identical schedule coordinates. NVFP4
    differs in its packed E2M1 operands and twice-as-dense E4M3 scale vectors.

    ``k_tile_unroll`` controls compiler unrolling of the outer K-tile loop;
    it is independent of operand buffering (``stages``). Larger factors can
    reduce loop/pipeline bookkeeping but increase compilation and code size.
    The default 1 preserves the existing schedule. This is a performance-only
    choice: FP32 accumulation order and all quantization policies are unchanged.
    """

    stages: int = 2
    scale_load_vec: int = 4
    scale_layout: str = "row_major"
    regional_scale_epilogue: Literal[
        "direct",
        "expanded_factors",
        "factorized",
        "fragment_registers",
        "product",
        "separate",
    ] = "direct"
    # ``warp_specialized`` hands the completed FP32 accumulator tile to
    # dedicated CUDA-core warps.  MMA can then start the next persistent tile
    # while those warps apply the outer regional factors and store BF16.
    regional_epilogue_schedule: Literal["mma", "warp_specialized"] = "mma"
    regional_epilogue_warps: Literal[1, 2, 4, 8] = 4
    regional_epilogue_registers: Literal[24, 32, 40, 48, 64, 80] = 48
    # Adjacent BF16 outputs sharing one regional-scale lookup. The enclosing
    # dynamic config ensures a packet cannot cross a weight-region boundary.
    regional_epilogue_values: Literal[1, 2, 4, 8] = 1
    k_tile_unroll: int = 1

    @property
    def num_epilogue_warps(self) -> int:
        return (
            self.regional_epilogue_warps
            if self.regional_epilogue_schedule == "warp_specialized"
            else 0
        )

    @property
    def num_threads(self) -> int:
        if self.mma_schedule == "pingpong":
            return 384
        return (self.num_mma_warps + 1 + self.num_epilogue_warps) * 32

    @property
    def native_operand_bits(self) -> int:
        return 4

    @property
    def scale_vector_size(self) -> int:
        return NVFP4_SF_VEC_SIZE

    @property
    def native_mma_k(self) -> int:
        return 64

    def rejection(self, problem: NVFP4Problem) -> str | None:
        if self.mma_schedule == "pingpong":
            from .pingpong import pingpong_rejection
            return pingpong_rejection(self, problem)
        try:
            problem.validate()
        except ValueError as exc:
            return str(exc)
        if self.tile_k % 64:
            return "NVFP4 tile K must be divisible by 64"
        if type(self.k_tile_unroll) is not int or self.k_tile_unroll not in (1, 2, 3, 4, 6, 8, 12):
            return "k_tile_unroll must be 1, 2, 3, 4, 6, 8, or 12"
        if self.tile_m == 64:
            return (
                "64-row NVFP4 GEMM is quarantined after large-grid scale mismatches; "
                "use 128/256-row CTAs with logical tail masking"
            )
        if self.tile_k == 64 and (
            self.a_swizzle not in ("none", "32b")
            or self.b_swizzle not in ("none", "32b")
        ):
            return (
                "NVFP4 K=64 GEMM requires none or 32-byte SMEM swizzles"
            )
        if self.scale_layout not in ("row_major", "mma128"):
            return "NVFP4 GEMM scales must use row_major or mma128 layout"
        packed_row_bytes = self.tile_k // 2
        for swizzle in (self.a_swizzle, self.b_swizzle):
            if {"none": 0, "32b": 32, "64b": 64, "128b": 128}.get(swizzle, 0) > packed_row_bytes:
                return "NVFP4 SMEM swizzle exceeds the packed K tile bytes"
        if self.regional_scale_epilogue not in (
            "direct",
            "expanded_factors",
            "factorized",
            "fragment_registers",
            "product",
            "separate",
        ):
            return (
                "NVFP4 regional_scale_epilogue must be direct, "
                "expanded_factors, factorized, fragment_registers, product, "
                "or separate"
            )
        if self.regional_epilogue_schedule not in ("mma", "warp_specialized"):
            return "regional epilogue schedule must be mma or warp_specialized"
        if self.regional_epilogue_schedule == "warp_specialized":
            return (
                "regional epilogue schedule is quarantined: runtime autotuning "
                "reproduced GPU hangs; use regional_epilogue_schedule='mma'"
            )
        if self.regional_epilogue_warps not in (1, 2, 4, 8):
            return "regional epilogue warps must be 1, 2, 4, or 8"
        if self.regional_epilogue_registers not in (24, 32, 40, 48, 64, 80):
            return "regional epilogue registers must be 24..80 in supported steps"
        if self.regional_epilogue_values not in (1, 2, 4, 8):
            return "regional epilogue values must be 1, 2, 4, or 8"
        if self.tile_n % self.regional_epilogue_values:
            return "regional epilogue packets must divide tile N"
        if self.num_threads > 1024:
            return "MMA, producer, and epilogue roles exceed 1024 CTA threads"
        if self.regional_epilogue_schedule == "warp_specialized":
            if self.epilogue != "direct":
                return "warp-specialized regional epilogue requires direct stores"
            if self.stages != 1:
                return "warp-specialized regional epilogue requires one operand stage"
            if self.tiles_per_cta < 2:
                return "warp-specialized regional epilogue requires 2+ tiles per CTA"
            q_bytes = (
                self.stages
                * (self.tile_m + self.tile_n)
                * self.tile_k
                * self.native_operand_bits
                // 8
            )
            scale_bytes = self.stages * (
                ((self.tile_m + 127) // 128) * 128
                + ((self.tile_n + 127) // 128) * 128
            ) * (self.tile_k // self.scale_vector_size)
            accumulator_handoff_bytes = self.tile_m * self.tile_n * 4
            if (
                q_bytes
                + scale_bytes
                + accumulator_handoff_bytes
                + SM120_GEMM_RUNTIME_SMEM_RESERVE_BYTES
                > SM120_SMEM_CAPACITY_BYTES
            ):
                return "warp-specialized FP32 handoff exceeds SM120 shared memory"
        if (self.tile_k // NVFP4_SF_VEC_SIZE) % self.scale_load_vec:
            return "scale_load_vec must divide the NVFP4 K-tile scale count"
        # The common checker uses native_operand_bits and scale_vector_size,
        # so its capacity model covers packed E2M1 and twice-dense E4M3 scales.
        # Explicit super is required for the class object returned by
        # dataclass(slots=True) on Python 3.12/PyTorch 2.12 environments.
        return super(NVFP4GemmConfig, self).rejection(problem)  # type: ignore[arg-type]


def _inference_l2_rejection(value: int | None) -> str | None:
    if value not in (None, 0, 32, 64, 128):
        return "L2 fetch granularity must be None, 0, 32, 64, or 128"
    return None


@dataclass(frozen=True, slots=True)
class NVFP4WeightPrequantConfig:
    """Per-call schedule for BF16 X and a TorchAO-packed NVFP4 W."""

    quant_x: NVFP4QuantConfig = NVFP4QuantConfig()
    gemm: NVFP4GemmConfig = NVFP4GemmConfig(
        epilogue="direct", store_vec=1
    )
    l2_fetch_granularity: int | None = None

    def rejection(self, problem: NVFP4Problem) -> str | None:
        if self.gemm.mma_schedule == "pingpong":
            return "packed NVFP4 inference uses row-major scales"
        # This path's public contract uses TorchAO tensor-current packing.
        # Reassociating the outer/block reciprocal changes E2M1 tie rounding
        # for non-power-of-two outer scales. Do not autotune numerical policy
        # as if it were an interchangeable schedule.
        if self.quant_x.scale_reciprocal != "direct":
            return "activation reciprocal quarantined for tensor-current packed inference; use direct"
        reason = self.quant_x.rejection(problem.m, problem.k)
        if reason is not None:
            return f"activation quantizer: {reason}"
        reason = NVFP4QuantConfig().rejection(problem.n, problem.k)
        if reason is not None:
            return f"AOT weight packing: {reason}"
        return (
            _inference_l2_rejection(self.l2_fetch_granularity)
            or self.gemm.rejection(problem)
        )


@dataclass(frozen=True, slots=True)
class NVFP4FullyPrequantConfig:
    """Per-call schedule when X and W are both TorchAO-packed NVFP4."""

    gemm: NVFP4GemmConfig = NVFP4GemmConfig(
        epilogue="direct", store_vec=1
    )
    l2_fetch_granularity: int | None = None

    def rejection(self, problem: NVFP4Problem) -> str | None:
        if self.gemm.mma_schedule == "pingpong":
            return "packed NVFP4 inference uses row-major scales"
        for label, rows in (("activation", problem.m), ("weight", problem.n)):
            reason = NVFP4QuantConfig().rejection(rows, problem.k)
            if reason is not None:
                return f"AOT {label} packing: {reason}"
        return (
            _inference_l2_rejection(self.l2_fetch_granularity)
            or self.gemm.rejection(problem)
        )


@dataclass(frozen=True, slots=True)
class NVFP4DynamicConfig:
    """Materialized per-call schedule for two dynamic BF16 operands."""

    quant: NVFP4QuantConfig = NVFP4QuantConfig()
    gemm: NVFP4GemmConfig = NVFP4GemmConfig(
        epilogue="direct", store_vec=1, a_swizzle="64b", b_swizzle="64b"
    )
    quant_launches: str = "dual"
    l2_fetch_granularity: int | None = None
    # A positive pair selects current, JIT-computed FP32 outer scales for
    # bounded row regions.  Zero on both operands selects the ordinary
    # tensor-scale/block-only materialized paths.  Keeping the policy in the
    # compound config makes region geometry a measured autotuning coordinate.
    x_scale_region_rows: int = 0
    weight_scale_region_rows: int = 0
    tensor_scale_mode: str = "power2"
    region_amax_load_bits: int = 128
    region_amax_unroll: int = 1
    region_waves: int = 4
    region_order: str = "x_first"
    region_ownership: str = "warp"
    # CUDA Programmatic Dependent Launch lets the native GEMM grid become
    # schedulable before the producer grid has completely retired.  The GEMM
    # still waits for all quantized operands to become visible, so this is a
    # schedule-only coordinate and never changes JIT row-region numerics.
    programmatic_dependent_launch: bool = False
    regional_rescale_values: Literal[1, 2, 4, 8, 16] = 8
    regional_rescale_warps: Literal[4, 8, 16] = 16
    regional_rescale_waves: Literal[1, 2, 3, 4, 6, 8] = 8

    @property
    def jit_row_region(self) -> bool:
        return bool(self.x_scale_region_rows or self.weight_scale_region_rows)

    def rejection(self, problem: NVFP4Problem) -> str | None:
        if self.quant_launches not in ("dual", "independent", "concurrent"):
            return "quant_launches must be dual, independent, or concurrent"
        if self.gemm.mma_schedule == "pingpong" and self.programmatic_dependent_launch:
            return "ping-pong does not support programmatic dependent launch"
        # The pointer-free block GEMM uses the packed E2M1 CTA value maps.
        # A 128-byte SMEM swizzle changes their top-level shape and CuTe rejects
        # the resulting TMA/CTA mapping before lowering.  This was confirmed by
        # every such candidate in the first revision-2 prospective run; keep it
        # out of the compiler rather than learning the same failure per shape.
        if self.gemm.mma_schedule != "pingpong" and (self.gemm.a_swizzle == "128b" or self.gemm.b_swizzle == "128b"):
            return "dynamic NVFP4 block GEMM does not support 128-byte swizzles"
        if bool(self.x_scale_region_rows) != bool(self.weight_scale_region_rows):
            return "JIT row-region scaling requires regions for both operands"
        if self.jit_row_region:
            if self.x_scale_region_rows < 1 or self.weight_scale_region_rows < 1:
                return "JIT row-region sizes must be positive"
            if self.tensor_scale_mode not in ("power2", "exact", "exact_four_over_six"):
                return "JIT row-region tensor_scale_mode must be power2, exact, or exact_four_over_six"
            if self.region_amax_load_bits not in (16, 32, 64, 128):
                return "region_amax_load_bits must be 16, 32, 64, or 128"
            if self.region_amax_unroll not in (1, 2, 4, 8):
                return "region_amax_unroll must be 1, 2, 4, or 8"
            if self.region_waves not in (1, 2, 3, 4, 6, 8):
                return "region_waves must be 1, 2, 3, 4, 6, or 8"
            if self.region_order not in ("x_first", "weight_first"):
                return "region_order must be x_first or weight_first"
            if self.region_ownership not in (
                "warp",
                "cta",
                "cta_cached",
            ):
                return (
                    "region_ownership must be warp, cta, or cta_cached"
                )
            if self.region_ownership == "cta_cached":
                blocks_per_row = problem.storage_k // NVFP4_SF_VEC_SIZE
                region_blocks = (
                    max(
                        self.x_scale_region_rows,
                        self.weight_scale_region_rows,
                    )
                    * blocks_per_row
                )
                task_groups = (
                    region_blocks + self.quant.blocks_per_warp - 1
                ) // self.quant.blocks_per_warp
                iterations = (
                    task_groups + self.quant.num_warps - 1
                ) // self.quant.num_warps
                cached_values_per_thread = (
                    iterations * self.quant.values_per_lane
                )
                if cached_values_per_thread > 64:
                    return (
                        "register-cached JIT region exceeds 64 BF16 values "
                        "per thread"
                    )
            if self.gemm.regional_scale_epilogue == "fragment_registers":
                if self.gemm.epilogue != "tma":
                    return "fragment-register epilogue requires TMA output"
                if (
                    self.gemm.tile_m != 128
                    or self.gemm.tile_n != 128
                    or self.gemm.atom_layout_n != 2
                ):
                    return (
                        "fragment-register epilogue requires the proven "
                        "128x128 atom-N=2 fragment layout"
                    )
                if self.gemm.regional_epilogue_values != 2:
                    return "fragment-register epilogue requires two-value pairs"
            if self.quant_launches != "dual":
                return "the first JIT row-region implementation uses one dual launch"
            if (
                self.weight_scale_region_rows
                % self.gemm.regional_epilogue_values
            ):
                return (
                    "regional epilogue packets must divide each weight region"
                )
            if (
                self.gemm.regional_scale_epilogue == "expanded_factors"
                and self.programmatic_dependent_launch
            ):
                return "expanded regional factors require ordinary launch ordering"
            if self.gemm.regional_scale_epilogue == "product":
                x_cache = (
                    self.gemm.tile_m + self.x_scale_region_rows - 2
                ) // self.x_scale_region_rows + 1
                w_cache = (
                    self.gemm.tile_n + self.weight_scale_region_rows - 2
                ) // self.weight_scale_region_rows + 1
                # Keep the product table bounded to 4 KiB. Larger tables erase
                # occupancy on SM120 and are better represented by the
                # independently tunable factorized cache.
                if x_cache * w_cache > 1024:
                    return "regional product cache exceeds its 4-KiB budget"
            if (
                self.gemm.regional_scale_epilogue == "separate"
                and self.tensor_scale_mode != "power2"
            ):
                return "separate regional rescale requires power-of-two scales"
            if (
                self.gemm.regional_scale_epilogue == "separate"
                and self.programmatic_dependent_launch
            ):
                return "separate regional rescale does not support dependent launch"
            if self.regional_rescale_values not in (1, 2, 4, 8, 16):
                return "regional rescale values must be 1, 2, 4, 8, or 16"
            if self.regional_rescale_warps not in (4, 8, 16):
                return "regional rescale warps must be 4, 8, or 16"
            if self.regional_rescale_waves not in (1, 2, 3, 4, 6, 8):
                return "regional rescale waves must be 1, 2, 3, 4, 6, or 8"
            if self.gemm.epilogue == "tma" and problem.k < 256:
                return (
                    "regional TMA epilogue requires K >= 256; small K uses "
                    "the direct epilogue to avoid disproportionate compilation"
                )
        elif self.programmatic_dependent_launch:
            return "programmatic dependent launch is implemented for JIT regions"
        native_scales = self.quant.scale_layout == "mma128"
        if native_scales != (
            self.gemm.scale_layout == "mma128" and self.gemm.scale_role == "tma"
        ):
            return (
                "dynamic NVFP4 quantizer and GEMM native scale transport "
                "must be selected together"
            )
        for label, rows in (("activation", problem.m), ("weight", problem.n)):
            reason = self.quant.rejection(rows, problem.k)
            if reason is not None:
                return f"{label} quantizer: {reason}"
        return (
            _inference_l2_rejection(self.l2_fetch_granularity)
            or self.gemm.rejection(problem)
        )


DEFAULT_NVFP4_GEMM_CONFIG = NVFP4GemmConfig()
DEFAULT_NVFP4_QUANT_CONFIG = NVFP4QuantConfig()
DEFAULT_NVFP4_SCALE_CONFIG = NVFP4ScaleConfig()
DEFAULT_NVFP4_DYNAMIC_CONFIG = NVFP4DynamicConfig()
NVFP4_KERNEL_REVISION = 8


__all__ = [
    "DEFAULT_NVFP4_DYNAMIC_CONFIG",
    "DEFAULT_NVFP4_GEMM_CONFIG",
    "DEFAULT_NVFP4_SCALE_CONFIG",
    "DEFAULT_NVFP4_QUANT_CONFIG",
    "NVFP4GemmConfig",
    "NVFP4DynamicConfig",
    "NVFP4FullyPrequantConfig",
    "NVFP4ScaleConfig",
    "NVFP4Problem",
    "NVFP4QuantConfig",
    "NVFP4WeightPrequantConfig",
    "NVFP4_KERNEL_REVISION",
    "NVFP4_SF_VEC_SIZE",
    "NVFP4_STORAGE_K_ALIGNMENT",
    "nvfp4_storage_k",
]
