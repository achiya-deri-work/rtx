"""Configuration and legality model for the fused MXFP8 linear kernels.

The configuration is intentionally broader than the first implemented kernel.  A
candidate is only sent to CuTe after :meth:`implementation_rejection` returns
``None``; this keeps every tuning dimension explicit without making no-op knobs
look like real benchmark results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
from itertools import product
from typing import Iterable, Iterator, Literal

LoadEngine = Literal["scalar", "cpasync", "tma"]
Schedule = Literal[
    "cooperative",
    "warp_specialized",
    "three_role",
    "pingpong",
]
MmaIssue = Literal["sync"]
Reduction = Literal["redux", "shuffle"]
QuantMath = Literal["fp32", "bf16x2"]
QuantAmax = Literal["fp32", "bf16_bits"]
ScaleRounding = Literal["floor", "infinity"]
Swizzle = Literal["none", "32b", "64b", "128b"]
Raster = Literal["m", "n"]
Reuse = Literal["none", "x", "weight"]
ClusterReuse = Literal["none", "a", "b"]
Epilogue = Literal["direct", "smem", "tma"]
SM120_SMEM_CAPACITY_BYTES = 101_376
# CuTe's prequantized GEMM wrapper adds pipeline barriers/descriptors outside
# the explicitly modeled operand storage. This reserve is part of legality,
# not an autotuner heuristic: a 101,376-byte raw tile launches as 102,400 B.
SM120_GEMM_RUNTIME_SMEM_RESERVE_BYTES = 1_024
# Staged fused kernels add TMA/quant pipeline state to ``SharedStorageStaged``.
# The struct is 1 KiB aligned, so reserve one complete alignment quantum beyond
# the explicitly modeled BF16/E4M3/E8M0/output arrays.
SM120_FUSED_RUNTIME_SMEM_RESERVE_BYTES = 1_024
SM120_REGISTERS_PER_CTA = 65_536


@dataclass(frozen=True, slots=True)
class MXFP8Problem:
    """A flattened ``[M, K] @ [N, K].T -> [M, N]`` linear problem."""

    m: int
    n: int
    k: int

    def validate(self) -> None:
        if min(self.m, self.n, self.k) <= 0:
            raise ValueError(f"M, N and K must be positive, got {self}")

    @property
    def storage_k(self) -> int:
        """Smallest MXFP8 block-aligned reduction extent.

        ``k`` is always the user-visible BF16 extent.  Kernels issue complete
        32-value scale blocks and predicate/zero-fill coordinates in
        ``[k, storage_k)``; no padded BF16 tensor exists in global memory.
        """

        return ((self.k + 31) // 32) * 32


@dataclass(frozen=True, slots=True)
class MXFP8FwdConfig:
    """One independently compilable forward schedule.

    Values are part of the cache/tuning key even when a backend has not been
    implemented yet.  Such candidates are rejected with a named reason.
    """

    # Tensor-core tile and warp arrangement.
    tile_m: int = 128
    tile_n: int = 128
    tile_k: int = 128
    atom_layout_m: int = 4
    atom_layout_n: int = 2
    num_mma_warps: int = 8

    # Load/quantization pipeline.
    load_engine: LoadEngine = "scalar"
    schedule: Schedule = "cooperative"
    # BF16 transport tile is independent of the 128-wide MXFP8 MMA macro tile.
    # A 32/64-wide load stage permits deeper TMA buffering within RTX SMEM.
    bf16_tile_k: int = 128
    bf16_swizzle: Swizzle = "128b"
    bf16_stages: int = 1
    mxfp8_stages: int = 1
    producer_warps: int = 0
    quantizer_warps: int = 8
    # SM120 rejects floating-point redux.sync, but unsigned integer redux is
    # legal.  Since abs(FP32) bit patterns have the same ordering as their
    # numerical values, the redux variant lowers amax to redux.sync.max.u32.
    reduction: Reduction = "shuffle"
    # Quantization arithmetic/conversion backend.  The packed path uses native
    # two-lane BF16 arithmetic and the SM120 BF16x2 -> E4M3x2 converter.
    quant_math: QuantMath = "fp32"
    quant_amax: QuantAmax = "fp32"
    # Training-safe round-to-infinity is the default. It advances the E8M0
    # exponent only when the exact E4M3 maximum (448) would otherwise clip.
    scale_rounding: ScaleRounding = "infinity"
    # Per-thread BF16 quantizer load width. Wider choices map to explicit
    # vector loads and are independently tuned from quant_vec/math.
    quant_load_bits: int = 16
    quant_vec: int = 1
    # Specialize operand address arithmetic rather than selecting A/B inside
    # each quantization task. Code size/register tradeoffs remain searchable.
    quant_schedule: str = "combined"
    quant_store_bits: int = 8
    # Zero uses just the MMA warps; additional cooperative warps quantize
    # operands and participate in CTA barriers, but do not issue MMA.
    cooperative_warps: int = 0
    quant_unroll: int = 1
    scalar_bounds: str = "always"
    k_unroll: int = 1

    # Hardware issue and resource controls.
    mma_issue: MmaIssue = "sync"
    num_threads: int = 256
    maxrregcount: int = 255
    producer_registers: int = 40
    quantizer_registers: int = 96
    consumer_registers: int = 232

    # Shared-memory and output policies.
    a_swizzle: Swizzle = "128b"
    b_swizzle: Swizzle = "128b"
    # Native E4M3 SMEM -> RMEM issue widths.  A and B are independent because
    # their fragment shapes and bank-conflict behavior can prefer different
    # ldmatrix transaction sizes.
    a_ldmatrix_matrices: int = 4
    b_ldmatrix_matrices: int = 4
    # E8M0 scale-fragment loads use universal S2R atoms; zero leaves CuTe's
    # auto-vectorizer in control, while 8 requests an explicit scalar byte.
    sfa_s2r_bits: int = 0
    sfb_s2r_bits: int = 0
    epilogue: Epilogue = "direct"
    epilogue_stages: int = 1
    store_vec: int = 1

    # Tile scheduling/reuse.
    persistent: bool = False
    persistent_waves: int = 1
    raster: Raster = "n"
    grid_swizzle: int = 1
    reuse: Reuse = "none"
    # SM120 has CTA clusters and DSMEM even though it lacks TMA multicast.
    # A clustered fused kernel can therefore quantize one native operand tile
    # in CTA 0 and publish that E4M3/E8M0 tile into each peer's local SMEM.
    cluster_reuse: ClusterReuse = "none"
    cluster_size: int = 1

    @property
    def native_operand_bits(self) -> int:
        """Physical SMEM width of one native tensor-core operand value."""

        return 8

    @property
    def smem_operand_bits(self) -> int:
        """Physical staged-SMEM allocation width for one native value."""

        return self.native_operand_bits

    @property
    def scale_vector_size(self) -> int:
        """Number of native values decoded by one block-scale byte."""

        return 32

    @property
    def smem_rmem_tile(self) -> tuple[int, int, int, int, int]:
        """CTA SMEM tile followed by the per-warp RMEM M/N tile.

        The RMEM dimensions are the spatial share owned by one MMA atom.  They
        are derived from the CTA tile and atom replication so the compound
        autotuning coordinate cannot silently disagree with generated code.
        """

        return (
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.tile_m // self.atom_layout_m,
            self.tile_n // self.atom_layout_n,
        )

    @property
    def bf16_pipeline(self) -> tuple[str, str, int, str, int]:
        """Coupled load/schedule/transport-tile/stage tuning coordinate."""

        return (
            self.load_engine,
            self.schedule,
            self.bf16_tile_k,
            self.bf16_swizzle,
            self.bf16_stages,
        )

    def cache_key(self) -> tuple[object, ...]:
        return tuple(getattr(self, field.name) for field in fields(self))

    def architecture_rejection(self, problem: MXFP8Problem) -> str | None:
        """Reject combinations that can never encode a legal SM120 MXFP8 op."""

        try:
            problem.validate()
        except ValueError as exc:
            return str(exc)
        if (self.tile_m not in (32,64) and self.tile_m % 128) or (self.tile_n != 64 and self.tile_n % 128):
            return "SM120 block-scale tiles require M=32/64 or M divisible by 128, N=64 or divisible by 128"
        if self.native_operand_bits != 8 and self.tile_n == 64:
            return "64-column tiles currently implement MXFP8 only"
        if self.tile_n == 64 and self.atom_layout_n != 2:
            return "64-column SFB copy partitions require two N atoms"
        if self.tile_n == 64 and self.tile_m >= 256 and self.load_engine == "cpasync":
            return "tall N=64 cp.async staging is quarantined after numerical failures"
        if self.native_operand_bits != 8 and self.tile_m == 32:
            return "32-row tiles currently implement MXFP8 only"
        if self.tile_k % 128:
            return "MXFP8/E8M0 SM120 scale layouts require tile K divisible by 128"
        if self.atom_layout_m * self.atom_layout_n != self.num_mma_warps:
            return "atom layout product must equal num_mma_warps"
        if self.atom_layout_m not in (2, 4, 8):
            return "SM120 SFA fragments require 2, 4, or 8 M atoms"
        if self.atom_layout_n not in (1, 2, 4):
            return "SM120 SFB fragments require 1, 2, or 4 N atoms"
        if self.num_threads > 1024:
            return "CUDA limits one CTA to at most 1024 threads"
        # The SM120 warp-level block-scale fragment mapping has a fixed N
        # quantum. N=64 uses two N atoms and a logically clipped SFB layout.
        # M=128 supports 2/4/8-way warp layouts, while the taller tiles
        # require eight M atoms so every SFA fragment has a matching copy
        # partition.  These constraints are verified by compilation and exact
        # device tests below rather than inferred from nominal tile divisibility.
        if self.tile_n != 64 * self.atom_layout_n and not (self.tile_n == 64 and self.atom_layout_n == 2):
            return "SM120 SFB fragments require tile_n == 64 * atom_layout_n"
        if self.tile_m in (256,384,512) and self.atom_layout_m != 8:
            return "the tall SFA fragment requires atom_layout_m == 8"
        if self.tile_m in (32,64) and self.atom_layout_m != 2:
            return "the 32/64-row SFA fragment requires atom_layout_m == 2"
        if self.quantizer_warps not in (1, 2, 4, 8, 16):
            return "quantizer_warps must be one of 1, 2, 4, 8, 16"
        expected_threads = 32 * (
            self.num_mma_warps
            + self.producer_warps
            + (self.quantizer_warps if self.schedule == "three_role" else 0)
        )
        if self.cooperative_warps not in (0,4,8,16,20,24,32):
            return "cooperative_warps must be 0/4/8/16/20/24/32"
        if self.cooperative_warps:
            if self.schedule != "cooperative" or self.load_engine != "scalar" or self.native_operand_bits != 8:
                return "extra cooperative quantizers currently require scalar MXFP8"
            if self.cooperative_warps < self.num_mma_warps:
                return "cooperative warp count cannot be below the MMA warp count"
            expected_threads = 32 * self.cooperative_warps
        if self.num_threads != expected_threads:
            return "num_threads does not match the selected pipeline roles"
        if self.bf16_stages not in (1, 2, 3, 4):
            return "bf16_stages must be one of 1, 2, 3, 4"
        if self.bf16_tile_k not in (32, 64, 128, 256):
            return "bf16_tile_k must be one of 32, 64, 128, 256"
        if self.tile_k % self.bf16_tile_k:
            return "MXFP8 tile K must be divisible by the BF16 transport tile K"
        swizzle_bytes = {"none": 0, "32b": 32, "64b": 64, "128b": 128}
        if swizzle_bytes[self.bf16_swizzle] > self.bf16_tile_k * 2:
            return "BF16 SMEM swizzle exceeds the transport tile's contiguous bytes"
        if self.mxfp8_stages not in (1, 2, 3, 4):
            return "mxfp8_stages must be one of 1, 2, 3, 4"
        if self.scale_rounding not in ("floor", "infinity"):
            return "scale_rounding must be floor or infinity"
        if self.quant_load_bits not in (16, 32, 64, 128):
            return "quantizer BF16 load width must be 16, 32, 64, or 128 bits"
        if self.quant_vec not in (1,2,4,8,16,32):
            return "quant_vec must be a power of two from 1 through 32"
        if self.native_operand_bits != 8 and self.quant_vec > 8:
            return "quant_vec above eight currently implements MXFP8 only"
        if self.quant_load_bits > self.quant_vec * 16:
            return "quantizer BF16 load width exceeds quant_vec"
        if (self.quant_vec * 16) % self.quant_load_bits:
            return "quant_vec must contain an integer number of BF16 vector loads"
        if self.quant_schedule not in ("combined", "split_a_b"):
            return "quant_schedule must be combined or split_a_b"
        if self.quant_store_bits not in (8,16,32,64) or (self.quant_vec*8)%self.quant_store_bits:
            return "quant_store_bits must divide the quantized per-thread vector (8/16/32/64)"
        if self.quant_unroll not in (1,2,4,8):
            return "quant_unroll must be 1/2/4/8"
        if type(self.k_unroll) is not int or self.k_unroll not in (1,2,3,4,6,8,12):
            return "k_unroll must be an integer in 1/2/3/4/6/8/12"
        if self.scalar_bounds not in ("always","auto"):
            return "scalar_bounds must be always or auto"
        if self.native_operand_bits != 8 and self.quant_store_bits != 8:
            return "wide quantizer shared stores currently support MXFP8 only"
        if self.a_ldmatrix_matrices not in (1, 2, 4):
            return "A ldmatrix width must be one of x1, x2, x4"
        if self.b_ldmatrix_matrices not in (1, 2, 4):
            return "B ldmatrix width must be one of x1, x2, x4"
        if self.sfa_s2r_bits not in (0, 8):
            return "SFA S2R width must be auto or 8 bits"
        if self.sfb_s2r_bits not in (0, 8):
            return "SFB S2R width must be auto or 8 bits"
        if self.epilogue_stages not in (1, 2, 3, 4):
            return "epilogue_stages must be one of 1, 2, 3, 4"
        staged_operand_bytes = (
            self.mxfp8_stages
            * (self.tile_m + self.tile_n)
            * self.tile_k
            * self.smem_operand_bits
            // 8
        )
        # SM120 scale blocks are physically padded to 128 rows/columns even
        # when the logical M tile is 64.
        staged_scale_bytes = (
            self.mxfp8_stages
            * (
                ((self.tile_m + 127) // 128) * 128
                + ((self.tile_n + 127) // 128) * 128
            )
            * (self.tile_k // self.scale_vector_size)
        )
        bf16_stage_bytes = 0
        if self.load_engine in ("cpasync", "tma"):
            bf16_stage_bytes = (
                self.bf16_stages
                * (self.tile_m + self.tile_n)
                * self.bf16_tile_k
                * 2
            )
        epilogue_bytes = 0
        if self.epilogue != "direct":
            epilogue_bytes = (
                self.epilogue_stages * self.tile_m * self.tile_n * 2
            )
        runtime_reserve = (
            SM120_FUSED_RUNTIME_SMEM_RESERVE_BYTES
            if self.load_engine != "scalar"
            else 0
        )
        if (
            staged_operand_bytes
            + staged_scale_bytes
            + bf16_stage_bytes
            + epilogue_bytes
            + runtime_reserve
            > SM120_SMEM_CAPACITY_BYTES
        ):
            return "MXFP8 operand stages exceed the SM120 shared-memory capacity"
        if self.grid_swizzle not in (1, 2, 4, 8):
            return "grid_swizzle must be one of 1, 2, 4, 8"
        if self.persistent_waves not in (1, 2, 3, 4):
            return "persistent_waves must be one of 1, 2, 3, 4"
        if self.cluster_size not in (1, 2, 4, 8):
            return "cluster_size must be one of 1, 2, 4, 8"
        if self.cluster_reuse not in ("none", "a", "b"):
            return "cluster_reuse must be none, a, or b"
        return None

    def implementation_rejection(self, problem: MXFP8Problem) -> str | None:
        """Return why this revision cannot execute a candidate, or ``None``."""

        return self.oriented_implementation_rejection(problem)

    def _implementation_rejection(self, problem: MXFP8Problem) -> str | None:
        """Schedule legality independent of the physical operand orientation."""

        reason = self.architecture_rejection(problem)
        if reason is not None:
            return reason
        if self.load_engine == "cpasync" and (
            problem.m % self.tile_m
            or problem.n % self.tile_n
            or problem.k % self.bf16_tile_k
        ):
            return "cp.async staging currently requires full M/N/K tiles"
        if (
            self.quant_load_bits > 16
            and self.load_engine != "scalar"
            and self.bf16_swizzle != "none"
        ):
            return "vector quantizer loads currently require unswizzled BF16 SMEM"
        if self.schedule == "pingpong":
            return "ping-pong warp specialization is not implemented"
        if self.schedule == "warp_specialized" and self.load_engine != "tma":
            return "warp-specialized forward requires the TMA load engine"
        if self.schedule == "three_role" and self.load_engine != "tma":
            return "three-role forward requires the TMA load engine"
        if self.schedule == "three_role" and self.quantizer_warps % 4:
            return "three-role quantizers must occupy complete warpgroups"
        if self.schedule in ("warp_specialized", "three_role"):
            requested_registers = 32 * (
                self.num_mma_warps * self.consumer_registers
                + self.producer_warps * self.producer_registers
                + (self.quantizer_warps * self.quantizer_registers
                   if self.schedule == "three_role" else 0)
            )
            # A decrease cannot request more registers than the initial CTA
            # allocation can possibly supply. The 800-thread/96-register
            # quantizer case faults with cudaErrorIllegalInstruction on SM120.
            initial_register_ceiling = min(self.maxrregcount, SM120_REGISTERS_PER_CTA // self.num_threads)
            decrease_registers = max(
                self.producer_registers,
                self.quantizer_registers if self.schedule == "three_role" else 0,
            )
            if decrease_registers > initial_register_ceiling:
                return "setmaxregister decrease exceeds the initial CTA register ceiling"
            if requested_registers > SM120_REGISTERS_PER_CTA:
                return "setmaxregister role budgets exceed the SM120 per-CTA register file"
        if self.load_engine == "cpasync" and self.schedule != "cooperative":
            return "cp.async staging currently uses the cooperative schedule"
        if self.schedule == "cooperative" and self.producer_warps != 0:
            return "cooperative schedule cannot reserve producer warps"
        if self.schedule in ("warp_specialized", "three_role") and self.producer_warps != 1:
            return "specialized schedules require one TMA producer warp"
        if self.schedule != "three_role" and self.quantizer_warps != self.num_mma_warps:
            return "non-three-role schedules quantize with every MMA warp"
        if (
            self.schedule == "three_role"
            and (self.tile_m > 128 or self.tile_n > 128)
            and (
                self.consumer_registers < 96
                or self.quantizer_warps != 4
            )
        ):
            return (
                "wide three-role CTAs require four quantizer warps and at least "
                "96 consumer registers"
            )
        if self.load_engine == "scalar" and self.bf16_stages != 1:
            return "BF16 stages only apply to staged load engines"
        if self.load_engine == "scalar" and self.bf16_tile_k != self.tile_k:
            return "BF16 transport tiles only apply to staged load engines"
        if self.load_engine == "scalar" and self.bf16_swizzle != "128b":
            return "BF16 SMEM swizzle only applies to staged load engines"
        if self.epilogue == "smem":
            return "synchronous SMEM epilogue is not implemented"
        if self.epilogue == "direct" and (
            self.epilogue_stages != 1 or self.store_vec != 1
        ):
            return "epilogue stages/store width only apply to the TMA epilogue"
        if self.epilogue == "tma" and self.store_vec not in (1, 2, 4):
            return "TMA epilogue stmatrix width must be x1, x2, or x4"
        if self.epilogue == "tma" and (
            problem.m % self.tile_m or problem.n % self.tile_n
        ):
            return "TMA epilogue currently requires full M/N output tiles"
        if self.reuse != "none" and not self.persistent:
            return "operand-locality scheduling requires a persistent CTA"
        if not self.persistent and self.persistent_waves != 1:
            return "persistent_waves only applies to a persistent CTA"
        if self.cluster_reuse == "none" and self.cluster_size != 1:
            return "cluster_size only applies to clustered operand reuse"
        if self.cluster_reuse != "none":
            if self.cluster_size == 1:
                return "clustered operand reuse requires at least two CTAs"
            if self.persistent:
                return "clustered operand reuse is not combined with persistence yet"
            cluster_transport = (
                (self.load_engine == "tma" and self.schedule == "three_role")
                or (
                    self.load_engine in ("scalar", "cpasync")
                    and self.schedule == "cooperative"
                )
            )
            if not cluster_transport:
                return (
                    "clustered operand reuse requires cooperative scalar/cp.async "
                    "or the three-role TMA schedule"
                )
            if self.mxfp8_stages != 1:
                return "clustered operand reuse currently requires one MXFP8 stage"
            m_tiles = (problem.m + self.tile_m - 1) // self.tile_m
            n_tiles = (problem.n + self.tile_n - 1) // self.tile_n
            if self.grid_swizzle != 1:
                return "clustered operand reuse currently requires grid_swizzle=1"
            if self.cluster_reuse == "a":
                if self.raster != "n":
                    return "clustered A reuse requires N-major rasterization"
                if self.a_swizzle != "none":
                    return "clustered A publication requires unswizzled A SMEM"
                if n_tiles % self.cluster_size:
                    return "N tile count must be divisible by the A-reuse cluster"
            else:
                if self.raster != "m":
                    return "clustered B reuse requires M-major rasterization"
                if self.b_swizzle != "none":
                    return "clustered B publication requires unswizzled B SMEM"
                if m_tiles % self.cluster_size:
                    return "M tile count must be divisible by the B-reuse cluster"
        baseline = MXFP8FwdConfig()
        if self.schedule == "cooperative" and (
            self.producer_registers != baseline.producer_registers
            or self.quantizer_registers != baseline.quantizer_registers
            or self.consumer_registers != baseline.consumer_registers
        ):
            return "role-specific register limits require a specialized schedule"
        if (
            self.schedule == "warp_specialized"
            and self.quantizer_registers != baseline.quantizer_registers
        ):
            return "quantizer register limit only applies to the three-role schedule"
        # These fields all select distinct generated code in the cooperative
        # kernel.  Dependent launch fields are included because changing the
        # atom layout recomputes them in ``normalize_fwd_config``.
        implemented = {
            "tile_m",
            "tile_n",
            "tile_k",
            "atom_layout_m",
            "atom_layout_n",
            "num_mma_warps",
            "quantizer_warps",
            "reduction",
            "quant_math",
            "quant_amax",
            "scale_rounding",
            "quant_load_bits",
            "load_engine",
            "schedule",
            "bf16_tile_k",
            "bf16_swizzle",
            "bf16_stages",
            "producer_warps",
            "quant_vec",
            "quant_schedule",
            "quant_store_bits",
            "cooperative_warps",
            "quant_unroll",
            "scalar_bounds",
            "mxfp8_stages",
            "k_unroll",
            "num_threads",
            "maxrregcount",
            "producer_registers",
            "quantizer_registers",
            "consumer_registers",
            "a_swizzle",
            "b_swizzle",
            "a_ldmatrix_matrices",
            "b_ldmatrix_matrices",
            "sfa_s2r_bits",
            "sfb_s2r_bits",
            "epilogue",
            "epilogue_stages",
            "store_vec",
            "persistent",
            "persistent_waves",
            "raster",
            "grid_swizzle",
            "reuse",
            "cluster_reuse",
            "cluster_size",
        }
        unsupported = [
            field.name
            for field in fields(self)
            if hasattr(baseline, field.name)
            and field.name not in implemented
            and getattr(self, field.name) != getattr(baseline, field.name)
        ]
        if unsupported:
            return "not implemented by cooperative kernel: " + ", ".join(unsupported)
        return None

    def oriented_implementation_rejection(
        self,
        problem: MXFP8Problem,
        a_orientation: str = "row",
        b_orientation: str = "row",
    ) -> str | None:
        """Validate the fused kernel for physical row or logical-transpose views.

        A transpose is represented only by the GMEM tensor layout ``(1, rows)``.
        TMA moves that physical layout into an MN-major staging tile. The
        cp.async path instead vectorizes the contiguous physical row basis and
        lands it in the same MN-major logical SMEM view. In both cases the
        quantizer emits the ordinary K-major FP8 MMA tile without a transpose.
        """

        reason = self._implementation_rejection(problem)
        if reason is not None:
            return reason
        if a_orientation not in ("row", "transpose"):
            return "A orientation must be row or transpose"
        if b_orientation not in ("row", "transpose"):
            return "B orientation must be row or transpose"
        if self.quant_vec > 8 and "transpose" in (a_orientation,b_orientation):
            return "quant_vec above eight currently requires row-oriented operands"
        if self.quant_store_bits > 16 and self.load_engine != "scalar" and "transpose" in (a_orientation,b_orientation):
            return "transposing ldmatrix quantizers currently support only scalar or paired shared stores"
        if self.load_engine == "tma":
            # Tensor-map byte strides must be multiples of 16. Logical
            # transposes change which extent is the physical BF16 row stride.
            # An aligned base pointer alone cannot satisfy this constraint.
            for label, stride in (
                ("A", problem.m if a_orientation == "transpose" else problem.k),
                ("B", problem.n if b_orientation == "transpose" else problem.k),
            ):
                if stride % 8:
                    return f"TMA {label} BF16 row stride must be divisible by 8 (16 bytes)"
        transposed = a_orientation == "transpose" or b_orientation == "transpose"
        if self.load_engine == "cpasync":
            cp_values = 128 // 16
            for tile_rows, orientation in (
                (self.tile_m, a_orientation),
                (self.tile_n, b_orientation),
            ):
                if orientation == "transpose" and self.num_threads % (
                    tile_rows // cp_values
                ):
                    return "logical-transpose cp.async has no aligned thread layout"
        if transposed and self.quant_load_bits != 16:
            transposed_ldmatrix = (
                self.load_engine in ("tma", "cpasync")
                and self.quant_load_bits == 128
                and self.quant_vec == 8
                and self.bf16_tile_k == 32
                and self.bf16_swizzle == "none"
            )
            if not transposed_ldmatrix:
                return (
                    "logical-transpose vector quantization requires the "
                    "staged ldmatrix x4 path (128-bit, quant_vec=8, "
                    "bf16_tile_k=32, unswizzled)"
                )
        return None


DEFAULT_MXFP8_FWD_CONFIG = MXFP8FwdConfig()
MXFP8_FWD_KERNEL_REVISION = 27


# Block coordinates supplement, rather than replace, their primitive fields.
# They let coordinate descent cross a slower intermediate configuration and
# directly enter small-SMEM/deep-pipeline or small-RMEM/many-warp basins.
SMEM_RMEM_TILE_COORDINATES: tuple[tuple[int, int, int, int, int], ...] = tuple(
    (smem_m, smem_n, smem_k, rmem_m, 32 if smem_n == 64 else 64)
    for smem_m, smem_n, smem_k in product(
        (64, 128, 256, 384, 512), (64, 128, 256), (128, 256)
    )
    for rmem_m in (16, 32, 48, 64)
    if smem_m % rmem_m == 0
)

# Wide CTAs reuse one quantized operand across multiple 128-wide output macro
# tiles, but they only fit when MXFP8 staging and the per-consumer register
# allocation change in the same proposal. Expose those coupled basin entries
# explicitly so coordinate descent never has to accept an illegal intermediate.
CTA_REUSE_TILE_COORDINATES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (128, 128, 2, 2, 192, 255),
    *tuple(
        (tile_m, tile_n, bf16_stages, 1, consumer_registers, 160)
        for tile_m, tile_n in ((128, 256), (256, 128))
        for bf16_stages in (1, 2)
        for consumer_registers in (96,)
    ),
)

# This compound move enters a legal DSMEM-sharing basin atomically. Individual
# cluster fields remain exposed as well, but ordinary coordinate descent must
# not be forced through an invalid cluster_size/reuse intermediate.
CLUSTER_REUSE_COORDINATES: tuple[tuple[str, int], ...] = (
    ("none", 1),
    ("a", 2),
    ("b", 2),
    ("a", 4),
    ("b", 4),
)

# Couple DSMEM publication to the fastest staged logical-transpose transport.
# The shared operand is loaded and quantized only by cluster rank zero; peers
# receive its native E4M3/E8M0 bytes directly in their local SMEM stage.
CPASYNC_CLUSTER_REUSE_COORDINATES: tuple[
    tuple[str, int, int, str, str], ...
] = (
    *tuple(
        (operand, cluster_size, bf16_stages, quant_math, quant_amax)
        for operand in ("a", "b")
        for cluster_size in (2, 4, 8)
        for bf16_stages in (1, 2, 3, 4)
        for quant_math in ("fp32", "bf16x2")
        for quant_amax in ("fp32", "bf16_bits")
    ),
)

BF16_PIPELINE_COORDINATES: tuple[tuple[str, str, int, str, int], ...] = (
    # Scalar anchors retain a route back from staged basins.
    ("scalar", "cooperative", 128, "128b", 1),
    ("scalar", "cooperative", 256, "128b", 1),
    # Complete staged neighborhoods.  Legality still accounts for the current
    # MXFP8 macro tile and other SMEM allocations before compilation.
    *tuple(
        (engine, schedule, tile_k, swizzle, stages)
        for engine, schedule in (
            ("cpasync", "cooperative"),
            ("tma", "cooperative"),
            ("tma", "warp_specialized"),
            ("tma", "three_role"),
        )
        for tile_k, swizzles, stage_values in (
            (32, ("none", "32b", "64b"), (1, 2, 3, 4)),
            (64, ("none", "32b", "64b", "128b"), (1, 2)),
            (128, ("none", "32b", "64b", "128b"), (1,)),
        )
        for swizzle in swizzles
        for stages in stage_values
    ),
)

CPASYNC_LDMATRIX_PIPELINE_COORDINATES: tuple[
    tuple[int, int, str, str], ...
] = tuple(
    (bf16_stages, mxfp8_stages, quant_math, quant_amax)
    for bf16_stages in (1, 2, 3, 4)
    for mxfp8_stages in (1, 2, 3, 4)
    for quant_math in ("fp32", "bf16x2")
    for quant_amax in ("fp32", "bf16_bits")
)

PERSISTENT_TMA_PIPELINE_COORDINATES: tuple[
    tuple[int, int, int, str], ...
] = tuple(
    (epilogue_stages, store_vec, persistent_waves, reuse)
    for epilogue_stages in (1, 2, 3)
    for store_vec in (1, 2, 4)
    for persistent_waves in (1, 2, 3, 4)
    for reuse in ("none", "x", "weight")
)


# These axes define the intended search space.  ``iter_fwd_candidates`` is lazy:
# the cross product is deliberately large enough for long, shape-local tuning.
FWD_SEARCH_SPACE: dict[str, tuple[object, ...]] = {
    "smem_rmem_tile": SMEM_RMEM_TILE_COORDINATES,
    "cta_reuse_tile": CTA_REUSE_TILE_COORDINATES,
    "cluster_reuse_tile": CLUSTER_REUSE_COORDINATES,
    "cpasync_cluster_reuse_tile": CPASYNC_CLUSTER_REUSE_COORDINATES,
    "bf16_pipeline": BF16_PIPELINE_COORDINATES,
    "cpasync_ldmatrix_pipeline": CPASYNC_LDMATRIX_PIPELINE_COORDINATES,
    "persistent_tma_pipeline": PERSISTENT_TMA_PIPELINE_COORDINATES,
    "tile_m": (32, 64, 128, 256, 384, 512),
    "tile_n": (64, 128, 256),
    "weight_reuse_tile": tuple(
        (m, engine, stages, group)
        for m in (64, 128, 256, 384, 512)
        for engine in ("scalar", "cpasync", "tma")
        for stages in ((1,) if engine == "scalar" else (1, 2, 3, 4))
        for group in (1, 2, 4, 8)
    ),
    "tile_k": (128, 256),
    "atom_layout_m": (2, 4, 8),
    "atom_layout_n": (1, 2, 4),
    "load_engine": ("scalar", "cpasync", "tma"),
    "schedule": ("cooperative", "warp_specialized", "three_role", "pingpong"),
    "bf16_tile_k": (32, 64, 128, 256),
    "bf16_swizzle": ("none", "32b", "64b", "128b"),
    "bf16_stages": (1, 2, 3, 4),
    "mxfp8_stages": (1, 2, 3, 4),
    "quantizer_warps": (4, 8, 16),
    "reduction": ("redux", "shuffle"),
    "quant_math": ("fp32", "bf16x2"),
    "quant_amax": ("fp32", "bf16_bits"),
    "quant_load_bits": (16, 32, 64, 128),
    "quant_vec": (1, 2, 4, 8,16,32),
    "quant_schedule": ("combined", "split_a_b"),
    "quant_store_bits": (8,16,32,64),
    "cooperative_warps": (0,4,8,16,20,24,32),
    "quant_unroll": (1,2,4,8),
    "scalar_bounds": ("always","auto"),
    "k_unroll": (1, 2, 3, 4, 6, 8, 12),
    "maxrregcount": (128, 160, 192, 224, 255),
    "producer_registers": (32, 40, 48, 56),
    "quantizer_registers": (64, 80, 96, 112, 128),
    "consumer_registers": (96, 128, 160, 192, 224, 232),
    "a_swizzle": ("none", "32b", "64b", "128b"),
    "b_swizzle": ("none", "32b", "64b", "128b"),
    "a_ldmatrix_matrices": (1, 2, 4),
    "b_ldmatrix_matrices": (1, 2, 4),
    "sfa_s2r_bits": (0, 8),
    "sfb_s2r_bits": (0, 8),
    "epilogue": ("direct", "smem", "tma"),
    "epilogue_stages": (1, 2, 3, 4),
    "store_vec": (1, 2, 4, 8),
    "persistent": (False, True),
    "persistent_waves": (1, 2, 3, 4),
    "raster": ("m", "n"),
    "grid_swizzle": (1, 2, 4, 8),
    "reuse": ("none", "x", "weight"),
    "cluster_reuse": ("none", "a", "b"),
    "cluster_size": (1, 2, 4, 8),
}

# Start with coordinates that usually dominate the schedule, then refine data
# movement and resource limits.  The order is persisted in each tuning record.
FWD_COORDINATE_ORDER: tuple[str, ...] = (
    # Block moves come first so the search can enter coupled basins without
    # requiring every slower one-field intermediate to win.
    "smem_rmem_tile",
    "cta_reuse_tile",
    "weight_reuse_tile",
    "cluster_reuse_tile",
    "cpasync_cluster_reuse_tile",
    "bf16_pipeline",
    "cpasync_ldmatrix_pipeline",
    "persistent_tma_pipeline",
    # Probe the data path before growing the CTA.  A 128x128 TMA tile fits in
    # SMEM, while a 256-row/column scalar winner can make every neighboring
    # TMA candidate illegal and strand ordinary coordinate descent.
    "load_engine",
    "quant_vec",
    "quant_schedule",
    "quant_store_bits",
    "quant_math",
    "quant_amax",
    "quant_load_bits",
    "tile_m",
    "tile_n",
    "tile_k",
    "schedule",
    "atom_layout_m",
    "atom_layout_n",
    "bf16_tile_k",
    "bf16_swizzle",
    "bf16_stages",
    "mxfp8_stages",
    "quantizer_warps",
    "reduction",
    "k_unroll",
    "a_swizzle",
    "b_swizzle",
    "a_ldmatrix_matrices",
    "b_ldmatrix_matrices",
    "sfa_s2r_bits",
    "sfb_s2r_bits",
    "epilogue",
    "epilogue_stages",
    "store_vec",
    "maxrregcount",
    "producer_registers",
    "quantizer_registers",
    "consumer_registers",
    "persistent",
    "persistent_waves",
    "raster",
    "grid_swizzle",
    "reuse",
    "cluster_reuse",
    "cluster_size",
)


def normalize_fwd_config(
    base: MXFP8FwdConfig | None = None,
    /,
    **updates: object,
) -> MXFP8FwdConfig:
    """Apply independent coordinates and recompute dependent launch fields."""

    values = asdict(base or DEFAULT_MXFP8_FWD_CONFIG)
    updates = dict(updates)
    compound_names = {
        "weight_reuse_tile",
        "smem_rmem_tile",
        "cta_reuse_tile",
        "cluster_reuse_tile",
        "cpasync_cluster_reuse_tile",
        "bf16_pipeline",
        "cpasync_ldmatrix_pipeline",
        "persistent_tma_pipeline",
    }
    unknown = set(updates).difference(values).difference(compound_names)
    if unknown:
        raise ValueError(f"unknown MXFP8 forward coordinates: {sorted(unknown)}")

    narrow = updates.pop("weight_reuse_tile", None)
    if narrow is not None:
        rows, engine, stages, group = narrow
        updates.update(tile_m=rows, tile_n=64, tile_k=128,
            atom_layout_m=2 if rows == 64 else 4 if rows == 128 else 8,
            atom_layout_n=2, load_engine=engine,
            schedule="warp_specialized" if engine == "tma" else "cooperative",
            bf16_tile_k=128 if engine == "scalar" else 32, bf16_stages=stages, mxfp8_stages=1,
            bf16_swizzle="128b" if engine == "scalar" else "none",
            quant_vec=4 if engine == "scalar" else 8,
            quant_load_bits=16 if engine == "scalar" else 128,
            cooperative_warps=0, persistent=False, persistent_waves=1,
            reuse="none", cluster_reuse="none", cluster_size=1,
            raster="m", grid_swizzle=group, maxrregcount=128,
            epilogue="direct", epilogue_stages=1)

    smem_rmem_tile = updates.pop("smem_rmem_tile", None)
    if smem_rmem_tile is not None:
        smem_m, smem_n, smem_k, rmem_m, rmem_n = smem_rmem_tile
        if smem_m % rmem_m or smem_n % rmem_n:
            raise ValueError(
                "SMEM M/N tile must be divisible by its RMEM M/N tile"
            )
        updates.update(
            tile_m=smem_m,
            tile_n=smem_n,
            tile_k=smem_k,
            atom_layout_m=smem_m // rmem_m,
            atom_layout_n=smem_n // rmem_n,
        )

    cta_reuse_tile = updates.pop("cta_reuse_tile", None)
    if cta_reuse_tile is not None:
        (
            tile_m,
            tile_n,
            bf16_stages,
            mxfp8_stages,
            consumer_registers,
            maxrregcount,
        ) = cta_reuse_tile
        updates.update(
            tile_m=tile_m,
            tile_n=tile_n,
            load_engine="tma",
            schedule="three_role",
            bf16_tile_k=32,
            bf16_swizzle="none",
            bf16_stages=bf16_stages,
            mxfp8_stages=mxfp8_stages,
            quantizer_warps=4,
            quant_vec=8,
            quant_load_bits=128,
            quant_math="bf16x2",
            quant_amax="bf16_bits",
            consumer_registers=consumer_registers,
            maxrregcount=maxrregcount,
        )

    cluster_reuse_tile = updates.pop("cluster_reuse_tile", None)
    if cluster_reuse_tile is not None:
        cluster_reuse, cluster_size = cluster_reuse_tile
        updates.update(
            cluster_reuse=cluster_reuse,
            cluster_size=cluster_size,
            load_engine="tma",
            schedule="three_role",
            bf16_tile_k=32,
            bf16_swizzle="none",
            bf16_stages=2,
            mxfp8_stages=1,
            quantizer_warps=4,
            quant_vec=8,
            quant_load_bits=128,
            quant_math="bf16x2",
            quant_amax="bf16_bits",
            a_swizzle="none" if cluster_reuse == "a" else "128b",
            b_swizzle="none" if cluster_reuse == "b" else "128b",
            raster="n" if cluster_reuse == "a" else "m",
            grid_swizzle=1,
        )

    bf16_pipeline = updates.pop("bf16_pipeline", None)
    if bf16_pipeline is not None:
        load_engine, schedule, bf16_tile_k, bf16_swizzle, bf16_stages = (
            bf16_pipeline
        )
        updates.update(
            load_engine=load_engine,
            schedule=schedule,
            bf16_tile_k=bf16_tile_k,
            bf16_swizzle=bf16_swizzle,
            bf16_stages=bf16_stages,
        )

    cpasync_ldmatrix_pipeline = updates.pop(
        "cpasync_ldmatrix_pipeline", None
    )
    if cpasync_ldmatrix_pipeline is not None:
        bf16_stages, mxfp8_stages, quant_math, quant_amax = (
            cpasync_ldmatrix_pipeline
        )
        updates.update(
            load_engine="cpasync",
            schedule="cooperative",
            bf16_tile_k=32,
            bf16_swizzle="none",
            bf16_stages=bf16_stages,
            mxfp8_stages=mxfp8_stages,
            producer_warps=0,
            quant_vec=8,
            quant_load_bits=128,
            quant_math=quant_math,
            quant_amax=quant_amax,
            cluster_reuse="none",
            cluster_size=1,
        )

    cpasync_cluster_reuse_tile = updates.pop(
        "cpasync_cluster_reuse_tile", None
    )
    if cpasync_cluster_reuse_tile is not None:
        (
            cluster_reuse,
            cluster_size,
            bf16_stages,
            quant_math,
            quant_amax,
        ) = cpasync_cluster_reuse_tile
        updates.update(
            cluster_reuse=cluster_reuse,
            cluster_size=cluster_size,
            load_engine="cpasync",
            schedule="cooperative",
            bf16_tile_k=32,
            bf16_swizzle="none",
            bf16_stages=bf16_stages,
            mxfp8_stages=1,
            producer_warps=0,
            quant_vec=8,
            quant_load_bits=128,
            quant_math=quant_math,
            quant_amax=quant_amax,
            a_swizzle="none" if cluster_reuse == "a" else "128b",
            b_swizzle="none" if cluster_reuse == "b" else "128b",
            raster="n" if cluster_reuse == "a" else "m",
            grid_swizzle=1,
            persistent=False,
            persistent_waves=1,
            reuse="none",
        )

    persistent_tma_pipeline = updates.pop("persistent_tma_pipeline", None)
    if persistent_tma_pipeline is not None:
        (
            epilogue_stages,
            store_vec,
            persistent_waves,
            reuse,
        ) = persistent_tma_pipeline
        updates.update(
            tile_m=64,
            tile_n=128,
            tile_k=128,
            atom_layout_m=2,
            atom_layout_n=2,
            load_engine="tma",
            schedule="three_role",
            bf16_tile_k=32,
            bf16_swizzle="none",
            bf16_stages=1,
            mxfp8_stages=1,
            quantizer_warps=4,
            quant_vec=8,
            quant_load_bits=128,
            quant_math="bf16x2",
            quant_amax="bf16_bits",
            epilogue="tma",
            epilogue_stages=epilogue_stages,
            store_vec=store_vec,
            persistent=True,
            persistent_waves=persistent_waves,
            reuse=reuse,
            cluster_reuse="none",
            cluster_size=1,
        )

    values.update(updates)
    if "bf16_tile_k" in updates and "bf16_swizzle" not in updates:
        tile_bytes = int(values["bf16_tile_k"]) * 2
        values["bf16_swizzle"] = (
            "128b" if tile_bytes >= 128 else "64b" if tile_bytes >= 64 else "32b"
        )
    if (
        ("tile_k" in updates or updates.get("load_engine") == "scalar")
        and "bf16_tile_k" not in updates
        and values["load_engine"] == "scalar"
    ):
        values["bf16_tile_k"] = values["tile_k"]
        values["bf16_swizzle"] = "128b"
    # Tile coordinates are compound schedule moves: the scale-fragment layout
    # requires a matching warp arrangement.  Explicit atom-layout updates still
    # win, which lets callers test/reject arbitrary combinations deliberately.
    if "tile_m" in updates and "atom_layout_m" not in updates:
        values["atom_layout_m"] = {
            32: 2,
            64: 2,
            128: 4,
            256: 8,
            384: 8,
            512: 8,
        }[int(values["tile_m"])]
    if "tile_n" in updates and "atom_layout_n" not in updates:
        values["atom_layout_n"] = max(2, int(values["tile_n"]) // 64)
    mma_warps = int(values["atom_layout_m"]) * int(values["atom_layout_n"])
    schedule = values["schedule"]
    producer_warps = 0 if schedule == "cooperative" else 1
    if schedule != "three_role":
        values["quantizer_warps"] = mma_warps
    elif "quantizer_warps" not in updates:
        values["quantizer_warps"] = min(4, mma_warps)
    role_quantizer_warps = (
        int(values["quantizer_warps"]) if schedule == "three_role" else 0
    )
    if (schedule in ("warp_specialized", "three_role") and mma_warps > 0
            and "consumer_registers" not in updates
            and updates.keys() & {"schedule", "atom_layout_m", "atom_layout_n", "quantizer_warps"}):
        # Reserve registers for producer and quantizer warps before assigning
        # the MMA warps their implicit budget. setmaxnreg uses multiples of 8.
        available = SM120_REGISTERS_PER_CTA // 32 - producer_warps * int(values["producer_registers"])
        available -= role_quantizer_warps * int(values["quantizer_registers"])
        ceiling = available // (8 * mma_warps) * 8
        if ceiling >= 24:
            values["consumer_registers"] = min(int(values["consumer_registers"]), ceiling)
    values.update(
        num_mma_warps=mma_warps,
        producer_warps=producer_warps,
        quantizer_warps=int(values["quantizer_warps"]),
        num_threads=32 * (int(values["cooperative_warps"]) or (mma_warps + producer_warps + role_quantizer_warps)),
    )
    return MXFP8FwdConfig(**values)


def fwd_config_to_dict(config: MXFP8FwdConfig) -> dict[str, object]:
    return asdict(config)


def fwd_config_from_dict(values: dict[str, object]) -> MXFP8FwdConfig:
    return normalize_fwd_config(**values)


def fwd_config_id(config: MXFP8FwdConfig) -> str:
    payload = json.dumps(
        fwd_config_to_dict(config), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()[:20]


def fwd_search_space_digest(
    axes: dict[str, Iterable[object]] | None = None,
) -> str:
    search = FWD_SEARCH_SPACE if axes is None else axes
    payload = {
        name: list(values)
        for name, values in search.items()
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def iter_fwd_candidates(
    axes: dict[str, Iterable[object]] | None = None,
) -> Iterator[MXFP8FwdConfig]:
    """Lazily generate schedule candidates, deriving dependent warp fields."""

    search = FWD_SEARCH_SPACE if axes is None else axes
    names = tuple(search)
    for values in product(*(search[name] for name in names)):
        kwargs = dict(zip(names, values, strict=True))
        yield normalize_fwd_config(**kwargs)
