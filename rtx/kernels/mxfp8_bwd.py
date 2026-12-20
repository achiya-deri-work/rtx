"""Legality and schedule model for MXFP8 linear backward on SM120.

Source orientation is represented exclusively by CuTe tensor layouts. A
logical transpose has shape ``[rows, K]`` and stride ``(1, rows)`` over the
original row-major allocation. No BF16 transpose kernel, SMEM transpose, or
temporary BF16 orientation buffer exists in the backward implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .mxfp8 import (
    DEFAULT_MXFP8_FWD_CONFIG,
    MXFP8FwdConfig,
    MXFP8Problem,
    SM120_FUSED_RUNTIME_SMEM_RESERVE_BYTES,
    SM120_SMEM_CAPACITY_BYTES,
)
from ..configs import MXFP8GemmConfig, MXFP8QuantConfig

BF16_DW_BACKEND = "cublas_bf16"


@dataclass(frozen=True, slots=True)
class MXFP8BwdMatmulConfig:
    """Logical source layouts, quantizers, GEMM, and reduction for one gradient.

    ``split_partition='uniform'`` preserves fixed ``reduction_tile`` chunks.
    ``'balanced'`` distributes K tiles across nonempty ranges with at most
    one tile of imbalance, derives ranges internally and requires a zero
    reduction_tile. Balanced execution is limited to decomposed FP32 workspace
    reduction; 64/128-way splits do not enable fused/atomic/cluster modes.
    """

    a_orientation: str = "row"
    b_orientation: str = "transpose"
    # ``fused`` runs the same BF16->E4M3/E8M0->MMA pipeline as dynamic
    # forward. ``decomposed`` remains as a measured reference and fallback.
    backend: str = "fused"
    fused: MXFP8FwdConfig = DEFAULT_MXFP8_FWD_CONFIG
    quant_launches: str = "separate"
    quant_a: MXFP8QuantConfig = MXFP8QuantConfig(
        load_bits=32,
        maxrregcount=96,
        persistent_waves=6,
        quant_amax="fp32",
        quant_math="fp32",
        scale_layout="mma128",
    )
    quant_b: MXFP8QuantConfig | None = None
    gemm: MXFP8GemmConfig = MXFP8GemmConfig(
        atom_layout_m=4,
        b_swizzle="128b",
        consumer_registers=232,
        producer_registers=64,
        scale_role="tma",
        scale_layout="mma128",
    )
    reduction: str = "full_fp32"
    split_reduction: int = 1
    reduction_tile: int = 0
    split_partition: str = "uniform"
    workspace_epilogue: str = "none"
    reduction_threads: int = 256
    reduction_vector: int = 4
    reduction_waves: int = 1
    tile_scheduler: str = "static"
    persistent_waves: int = 1
    tiles_per_cta: int = 1
    reuse_operand: str = "none"
    tile_locality: str = "raster"

    def resolved_quant_b(self) -> MXFP8QuantConfig:
        return self.quant_a if self.quant_b is None else self.quant_b

    def normalized(self) -> "MXFP8BwdMatmulConfig":
        quant_b = self.resolved_quant_b()
        return replace(self, quant_b=None if quant_b == self.quant_a else quant_b)

    def _pads_native_reduction(self, problem: MXFP8Problem) -> bool:
        """Only standalone transpose/transpose workspace dW owns a padded K."""
        return (
            problem.k % 128 != 0 and self.backend == "decomposed"
            and self.reduction == "split_fp32_workspace"
            and self.a_orientation == self.b_orientation == "transpose"
            and self.quant_launches == "separate"
            and self.gemm.scale_layout in ("mma128", "mma64x128")
        )

    def _packed_reduction_k(self, problem: MXFP8Problem) -> int:
        return ((problem.k + 127) // 128 * 128 if self._pads_native_reduction(problem)
                else problem.storage_k)

    def rejection(self, problem: MXFP8Problem) -> str | None:
        if self.a_orientation not in ("row", "transpose"):
            return "A orientation must be row or transpose"
        if self.b_orientation not in ("row", "transpose"):
            return "B orientation must be row or transpose"
        if self.backend == BF16_DW_BACKEND:
            if (self.a_orientation, self.b_orientation) != ("transpose", "transpose"):
                return "cuBLAS BF16 is a transpose/transpose dW backend only"
            if (self.reduction != "full_fp32" or self.split_reduction != 1
                    or self.reduction_tile != 0 or self.split_partition != "uniform"
                    or self.workspace_epilogue != "none" or self.tile_scheduler != "static"):
                return "cuBLAS BF16 dW owns its FP32 reduction and scheduling"
            if max(problem.m, problem.n, problem.k) >= 2**31:
                return "cuBLAS BF16 dW dimensions must fit int32"
            return None
        if self.backend not in ("fused", "decomposed"):
            return "backend must be fused, decomposed, or cublas_bf16"
        if self.split_partition not in ("uniform", "balanced"):
            return "split_partition must be uniform or balanced"
        if self.split_partition == "balanced" and (
            self.backend != "decomposed" or self.reduction != "split_fp32_workspace"
        ):
            return "balanced partitions require decomposed FP32 workspace reduction"
        if self.backend == "fused":
            if self.reduction not in (
                "full_fp32",
                "split_fp32_workspace",
                "split_fp32_atomic",
                "cluster_fp32",
            ):
                return "unknown reduction strategy"
            if self.split_reduction not in (1, 2, 4, 8, 16, 32):
                return "split_reduction must be 1, 2, 4, 8, 16, or 32"
            if type(self.reduction_tile) is not int or self.reduction_tile < 0:
                return "unsupported reduction tile"
            if self.workspace_epilogue not in (
                "none",
                "serial",
                "tree",
                "persistent_tree",
            ):
                return "unknown workspace epilogue"
            if self.reduction_threads not in (64, 128, 256, 512, 1024):
                return "reduction_threads must be 64, 128, 256, 512, or 1024"
            if self.reduction_vector not in (1, 2, 4, 8):
                return "reduction_vector must be 1, 2, 4, or 8"
            if self.reduction_waves not in (1, 2, 3, 4, 6, 8):
                return "reduction_waves must be 1, 2, 3, 4, 6, or 8"
            if self.reduction == "full_fp32" and (
                self.split_reduction != 1
                or self.reduction_tile != 0
                or self.workspace_epilogue != "none"
            ):
                return "full reduction has no split/workspace coordinates"
            if self.reduction != "full_fp32" and self.split_reduction == 1:
                return "split/cluster reductions require more than one partition"
            if self.reduction in (
                "split_fp32_workspace",
                "split_fp32_atomic",
                "cluster_fp32",
            ):
                if (
                    self.reduction == "split_fp32_workspace"
                    and self.workspace_epilogue == "none"
                ):
                    return "split workspace reduction requires an epilogue"
                if (
                    self.reduction == "split_fp32_atomic"
                    and self.workspace_epilogue != "none"
                ):
                    return "atomic split reduction does not use a workspace epilogue"
                if self.reduction == "cluster_fp32":
                    if self.split_reduction not in (2, 4, 8):
                        return "cluster reduction requires 2, 4, or 8 CTAs"
                    if self.workspace_epilogue != "none":
                        return "cluster reduction does not use a workspace epilogue"
                    if self.fused.cluster_reuse != "none":
                        return "cluster reduction cannot also cluster operand reuse"
                    fused = self.fused
                    staged_bytes = (
                        fused.mxfp8_stages
                        * (fused.tile_m + fused.tile_n)
                        * fused.tile_k
                    )
                    scale_bytes = (
                        fused.mxfp8_stages
                        * (
                            ((fused.tile_m + 127) // 128) * 128
                            + ((fused.tile_n + 127) // 128) * 128
                        )
                        * (fused.tile_k // 32)
                    )
                    bf16_bytes = (
                        fused.bf16_stages
                        * (fused.tile_m + fused.tile_n)
                        * fused.bf16_tile_k
                        * 2
                        if fused.load_engine in ("cpasync", "tma")
                        else 0
                    )
                    runtime_reserve = (
                        SM120_FUSED_RUNTIME_SMEM_RESERVE_BYTES
                        if fused.load_engine != "scalar"
                        else 0
                    )
                    if (
                        staged_bytes
                        + scale_bytes
                        + bf16_bytes
                        + runtime_reserve
                        + 16
                        > SM120_SMEM_CAPACITY_BYTES
                    ):
                        return "cluster reduction exceeds SM120 shared-memory capacity"
                if not (
                    (self.split_reduction - 1) * self.reduction_tile < problem.k
                    <= self.split_reduction * self.reduction_tile
                ):
                    return "split count/tile must cover K without an empty partition"
                if self.reduction_tile % self.fused.bf16_tile_k:
                    return "reduction tile must be divisible by the BF16 transport tile"
                if self.fused.epilogue != "direct":
                    return "split partials require fused.epilogue='direct'"
                if self.reduction == "cluster_fp32" and self.fused.persistent:
                    return "cluster split reduction has a fixed CTA topology"
            reason = self.fused.oriented_implementation_rejection(
                problem, self.a_orientation, self.b_orientation
            )
            if reason is not None:
                return f"fused kernel: {reason}"
            if self.tile_scheduler != "static":
                return (
                    "use fused.persistent/reuse for fused backward scheduling; "
                    "legacy decomposed tile_scheduler coordinates are inactive"
                )
            return None
        if self.quant_launches not in ("dual", "separate"):
            return "quant_launches must be dual or separate"
        if problem.k%32 and self.quant_launches!='separate':
            return "ragged decomposed reductions require separate quantizer launches"
        quant_b = self.resolved_quant_b()
        pad_native_k = self._pads_native_reduction(problem)
        reason = (
            self.quant_a._transposed_rejection(problem.m, problem.k, pad_native_k=pad_native_k)
            if self.a_orientation == "transpose"
            else self.quant_a.rejection(problem.m, problem.k)
        )
        if reason is not None:
            return f"A quantizer: {reason}"
        reason = (
            quant_b._transposed_rejection(problem.n, problem.k, pad_native_k=pad_native_k)
            if self.b_orientation == "transpose"
            else quant_b.rejection(problem.n, problem.k)
        )
        if reason is not None:
            return f"B quantizer: {reason}"
        if self.a_orientation == "transpose" and problem.m % 32:
            return "logical-transpose A rows must be divisible by 32"
        if self.b_orientation == "transpose" and problem.n % 32:
            return "logical-transpose B rows must be divisible by 32"
        expected_layouts = {
            "row_major": ("row_major", "row_major"),
            "mma128": ("mma128", "mma128"),
            "mma64x128": ("mma64", "mma128"),
        }
        expected = expected_layouts.get(self.gemm.scale_layout)
        actual = (self.quant_a.scale_layout, quant_b.scale_layout)
        if expected is None or actual != expected:
            return (
                f"GEMM scale layout {self.gemm.scale_layout!r} requires "
                f"quantizer layouts {expected}, got {actual}"
            )
        if self.quant_launches == "dual":
            if self.a_orientation == self.b_orientation and quant_b != self.quant_a:
                return "same-orientation dual quantization requires identical schedules"
            if self.a_orientation != self.b_orientation and (
                quant_b.num_warps != self.quant_a.num_warps
            ):
                return "mixed-orientation dual quantization requires one warp count"
        if self.reduction not in (
            "full_fp32",
            "split_fp32_workspace",
            "split_fp32_atomic",
            "cluster_fp32",
        ):
            return "unknown reduction strategy"
        if self.gemm.mma_schedule == "pingpong" and self.reduction != "full_fp32":
            return "ping-pong requires an unsplit reduction"
        if self.split_reduction not in (1, 2, 4, 8, 16, 32, 64, 128):
            return "decomposed split_reduction must be a power of two up to 128"
        if self.split_reduction > 32 and self.reduction != 'split_fp32_workspace':
            return "large splits require decomposed FP32 workspace reduction"
        # Packed GEMM accepts any nonnegative tile-K multiple; restricting
        # chunks to powers of two makes many long ragged reductions unreachable.
        if type(self.reduction_tile) is not int or self.reduction_tile < 0:
            return "unsupported reduction tile"
        if self.workspace_epilogue not in (
            "none",
            "serial",
            "tree",
            "persistent_tree",
        ):
            return "unknown workspace epilogue"
        if self.reduction_threads not in (64, 128, 256, 512, 1024):
            return "reduction_threads must be 64, 128, 256, 512, or 1024"
        if self.reduction_vector not in (1, 2, 4, 8):
            return "reduction_vector must be 1, 2, 4, or 8"
        if self.reduction_waves not in (1, 2, 3, 4, 6, 8):
            return "reduction_waves must be 1, 2, 3, 4, 6, or 8"
        if self.reduction == "full_fp32" and (
            self.split_reduction != 1
            or self.reduction_tile != 0
            or self.workspace_epilogue != "none"
        ):
            return "full reduction has no split/workspace coordinates"
        if self.reduction != "full_fp32" and self.split_reduction == 1:
            return "split/cluster reductions require more than one partition"
        if self.reduction in (
            "split_fp32_workspace",
            "split_fp32_atomic",
            "cluster_fp32",
        ):
            if (
                self.reduction == "split_fp32_workspace"
                and self.workspace_epilogue == "none"
            ):
                return "split workspace reduction requires an epilogue"
            if (
                self.reduction == "split_fp32_atomic"
                and self.workspace_epilogue != "none"
            ):
                return "atomic split reduction does not use a workspace epilogue"
            if self.reduction == "cluster_fp32":
                if self.split_reduction not in (2, 4, 8):
                    return "cluster reduction requires 2, 4, or 8 CTAs"
                if self.workspace_epilogue != "none":
                    return "cluster reduction does not use a workspace epilogue"
            if self.split_partition == "balanced":
                if self.reduction_tile != 0:
                    return "balanced partitions derive their ranges; reduction_tile must be zero"
                if self.split_reduction > (problem.k+self.gemm.tile_k-1)//self.gemm.tile_k:
                    return "balanced partitions require at least one K tile per split"
            else:
                if not (
                    (self.split_reduction - 1) * self.reduction_tile < problem.k
                    <= self.split_reduction * self.reduction_tile
                ):
                    return "split count/tile must cover K without an empty partition"
                if self.reduction_tile % self.gemm.tile_k:
                    return "reduction tile must be divisible by GEMM tile_k"
            if self.gemm.epilogue != "direct" or self.gemm.store_vec != 1:
                return "decomposed split/cluster reduction requires direct GEMM output"
            if self.gemm.tiles_per_cta != 1:
                return "decomposed split-K cannot also use multi-output persistence"
        if self.tile_scheduler not in ("static", "persistent"):
            return "tile_scheduler must be static or persistent"
        if self.persistent_waves not in (1, 2, 3, 4, 6, 8):
            return "persistent_waves must be 1, 2, 3, 4, 6, or 8"
        if self.tiles_per_cta not in (1, 2, 3, 4, 8):
            return "tiles_per_cta must be 1, 2, 3, 4, or 8"
        if self.reuse_operand not in ("none", "a", "b", "both"):
            return "reuse_operand must be none, a, b, or both"
        if self.tile_locality not in (
            "raster",
            "same_a",
            "same_b",
            "serpentine",
            "l2_wave",
        ):
            return "unknown tile locality policy"
        if self.tile_scheduler == "static" and (
            self.persistent_waves != 1
            or self.tiles_per_cta != 1
            or self.reuse_operand != "none"
            or self.tile_locality != "raster"
        ):
            return "static tile scheduling has no persistence/reuse coordinates"
        gemm_problem = (MXFP8Problem(problem.m, problem.n, self._packed_reduction_k(problem))
                        if pad_native_k else problem)
        return self.gemm.rejection(gemm_problem)

    def implementation_rejection(self, problem: MXFP8Problem) -> str | None:
        reason = self.rejection(problem)
        if reason is not None:
            return reason
        if self.backend == "fused":
            return None
        if self.tile_scheduler != "static":
            return "persistent/multi-output backward GEMM is not implemented yet"
        return None


def _default_dx_config() -> MXFP8BwdMatmulConfig:
    base = MXFP8BwdMatmulConfig(
        a_orientation="row", b_orientation="transpose"
    )
    transposed = replace(
        base.quant_a,
        quant_vec=4,
        load_bits=32,
        quant_store_bits=32,
        transposed_tile_rows=128,
    )
    return replace(base, quant_b=transposed)


def _default_dw_config() -> MXFP8BwdMatmulConfig:
    base = MXFP8BwdMatmulConfig(
        a_orientation="transpose", b_orientation="transpose"
    )
    transposed = replace(
        base.quant_a,
        quant_vec=4,
        load_bits=32,
        quant_store_bits=32,
        transposed_tile_rows=128,
    )
    return replace(base, quant_a=transposed)


@dataclass(frozen=True, slots=True)
class MXFP8BwdConfig:
    """Full backward for ``Y[M,N] = X[M,K] @ W[N,K].T``.

    ``serial_reuse_partials`` explicitly retains a paired serial arena even
    for partial requests. It can save memory when both legs are used, but
    allocates the unused leg for single-gradient workloads. Ownership and
    eviction are charged to the paired cache, not the partial cache.
    """

    dx: MXFP8BwdMatmulConfig = field(default_factory=_default_dx_config)
    dw: MXFP8BwdMatmulConfig = field(default_factory=_default_dw_config)
    execution_order: str = "dx_first"
    stream_schedule: str = "single"
    quant_schedule: str = "per_matmul"
    operand_storage: str = "separate"

    def normalized(self) -> "MXFP8BwdConfig":
        return replace(self, dx=self.dx.normalized(), dw=self.dw.normalized())

    def rejection(self, forward: MXFP8Problem) -> str | None:
        try:
            forward.validate()
        except ValueError as exc:
            return str(exc)
        if self.execution_order not in ("dx_first", "dw_first", "interleaved"):
            return "execution_order must be dx_first, dw_first, or interleaved"
        if self.stream_schedule not in ("single", "dual_stream", "graph"):
            return "stream_schedule must be single, dual_stream, or graph"
        if self.quant_schedule not in ("per_matmul", "quad", "shared_g_quad", "vector_quad"):
            return "quant_schedule must be per_matmul, quad, shared_g_quad, or vector_quad"
        if self.operand_storage not in ('separate', 'serial_reuse', 'serial_reuse_partials'):
            return 'operand_storage must be separate, serial_reuse or serial_reuse_partials'
        if self.operand_storage in ('serial_reuse', 'serial_reuse_partials') and (
            self.stream_schedule != 'single' or self.quant_schedule != 'per_matmul'
            or self.execution_order not in ('dx_first', 'dw_first')
            or self.dx.backend != 'decomposed' or self.dw.backend != 'decomposed'
        ):
            return 'serial operand reuse requires serial per-matmul decomposed dX/dW'
        if (self.dx.a_orientation, self.dx.b_orientation) != ("row", "transpose"):
            return "dX requires logical layouts A=row and B=transpose"
        if (self.dw.a_orientation, self.dw.b_orientation) != (
            "transpose",
            "transpose",
        ):
            return "dW requires logical layouts A=transpose and B=transpose"
        reason = self.dx.rejection(MXFP8Problem(forward.m, forward.k, forward.n))
        if reason is not None:
            return f"dX: {reason}"
        reason = self.dw.rejection(MXFP8Problem(forward.n, forward.k, forward.m))
        if reason is not None:
            return f"dW: {reason}"
        return None

    def implementation_rejection(self, forward: MXFP8Problem) -> str | None:
        reason = self.rejection(forward)
        if reason is not None:
            return reason
        if self.execution_order == "interleaved":
            if self.stream_schedule != "single":
                return "interleaved execution requires the single-stream schedule"
            if self.dx.backend != "decomposed" or self.dw.backend != "decomposed":
                return "interleaved execution requires two decomposed matmuls"
        if self.stream_schedule == "graph":
            return f"stream schedule {self.stream_schedule!r} is not implemented yet"
        if self.quant_schedule in ("quad", "shared_g_quad", "vector_quad"):
            if self.dx.backend != "decomposed" or self.dw.backend != "decomposed":
                return "quad quantization requires two decomposed matmuls"
            if self.dx.quant_launches != "dual" or self.dw.quant_launches != "dual":
                return "quad quantization requires dual per-matmul quantizer configs"
            transposed = self.dx.resolved_quant_b()
            if self.dw.quant_a != transposed or self.dw.resolved_quant_b() != transposed:
                return "quad quantization requires one shared transposed schedule"
            if self.dx.quant_a.num_warps != transposed.num_warps:
                return "quad quantization requires one CTA warp count"
            if self.quant_schedule == "vector_quad":
                if any(v % 128 for v in (forward.m, forward.n, forward.k)):
                    return "vector_quad requires complete 128-wide tiles"
                if max(forward.m * forward.n, forward.m * forward.k, forward.k * forward.n) >= 2**31:
                    return "vector_quad exceeds signed index capacity"
                for q in (self.dx.quant_a, transposed):
                    if (q.scale_layout, q.quant_math, q.quant_amax, q.scale_rounding) != (
                        "mma128", "fp32", "fp32", "infinity"
                    ):
                        return "vector_quad requires MMA128 and FP32 infinity scaling"
            if self.quant_schedule == "shared_g_quad":
                if self.dx.quant_a != transposed:
                    return "shared-G quad requires one quantization schedule"
                if (
                    transposed.transposed_tile_rows
                    != transposed.transposed_tile_k
                ):
                    return "shared-G quad requires a square SMEM tile"
                rows_per_phase = (
                    transposed.num_warps // 2 * transposed.quant_vec
                )
                if transposed.transposed_tile_rows % rows_per_phase:
                    return "shared-G tile rows must divide the two warp groups"
                if transposed.transposed_load_engine == "cp_async":
                    values_per_load = transposed.load_bits // 16
                    partition_values = values_per_load * 4
                    row_threads = (
                        transposed.transposed_tile_rows // partition_values
                    )
                    if (
                        transposed.transposed_tile_rows % partition_values
                        or row_threads > 16
                        or 16 % row_threads
                    ):
                        return "shared-G cp.async tile has no aligned copy partition"
                shared_smem = (
                    transposed.transposed_tile_rows
                    * (
                        transposed.transposed_tile_k
                        + transposed.transposed_smem_padding
                    )
                    * 2
                    + 2
                    * transposed.transposed_tile_rows
                    * (transposed.transposed_tile_k // 32)
                )
                if shared_smem > SM120_SMEM_CAPACITY_BYTES:
                    return "shared-G quantizer exceeds SM120 shared-memory capacity"
        reason = self.dx.implementation_rejection(
            MXFP8Problem(forward.m, forward.k, forward.n)
        )
        if reason is not None:
            return f"dX: {reason}"
        reason = self.dw.implementation_rejection(
            MXFP8Problem(forward.n, forward.k, forward.m)
        )
        return None if reason is None else f"dW: {reason}"


DEFAULT_FUSED_MXFP8_BWD_CONFIG = MXFP8BwdConfig()


DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG = replace(
    DEFAULT_FUSED_MXFP8_BWD_CONFIG,
    dx=replace(DEFAULT_FUSED_MXFP8_BWD_CONFIG.dx, backend="decomposed"),
    dw=replace(DEFAULT_FUSED_MXFP8_BWD_CONFIG.dw, backend="decomposed"),
)

DEFAULT_DUAL_DECOMPOSED_MXFP8_BWD_CONFIG = replace(
    DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG,
    dx=replace(
        DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG.dx,
        quant_launches="dual",
    ),
    dw=replace(
        DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG.dw,
        quant_launches="dual",
    ),
)

DEFAULT_DECOMPOSED_MXFP8_BWD_CONFIG = replace(
    DEFAULT_DUAL_DECOMPOSED_MXFP8_BWD_CONFIG,
    quant_schedule="quad",
    stream_schedule="dual_stream",
)

# The fused families are searchable, but until their CTAs share quantized
# operands the measured quantize-once implementation is the safe runtime seed.
DEFAULT_MXFP8_BWD_CONFIG = DEFAULT_DECOMPOSED_MXFP8_BWD_CONFIG


__all__ = [
    "DEFAULT_MXFP8_BWD_CONFIG",
    "DEFAULT_DECOMPOSED_MXFP8_BWD_CONFIG",
    "DEFAULT_DUAL_DECOMPOSED_MXFP8_BWD_CONFIG",
    "DEFAULT_FUSED_MXFP8_BWD_CONFIG",
    "DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG",
    "MXFP8BwdConfig",
    "MXFP8BwdMatmulConfig",
]
