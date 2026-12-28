"""Opt-in grouped SiTU on SM120. NVFP4 forward and paired MS-EDEN backward."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .experimental_situ_eden import SiTUSchedule, _alloc, _check_buffers, _SiTU

# Rows x columns x threads. The 64-slot kernels keep one complete
# RHT16 group in a lane and reuse the 128-slot fallback for partial grads.
_REUSE_TILES = {"64x32x128": (32, 128), "64x64x256": (64, 256)}

_PAIRED = ("paired", "paired_wide", "paired_fma", "paired_stream", "paired_panel")
_JOINT_BANKS = ("joint_cta", "local_cta", "joint_stream", "local_stream")
_PARALLEL_BANKS = ("parallel_cta", "parallel_stream")


@dataclass(frozen=True)
class _ExpertPlan(SiTUSchedule):
    save_tokens: bool = False
    rotation_size: int = 128
    token_tile: bool = False
    token_stripe: bool = False
    token_parallel: bool = False
    reuse_x: str = ""
    reuse_z: str = ""
    paired_mode: str = ""
    wide_route: bool = False
    down_peaks: bool = False
    packed_gather: bool = False
    partner_fusion: str = "none"
    square_weights: bool = False
    graph_cast: bool = False
    fixed_weight_scale: bool = False
    scatter_input: bool = False
    down_panel: int = 0
    weights_first: bool = False
    grouped_scales: bool = False
    scatter_dy: bool = False
    overlap_scan: str = ""
    wide_down: bool = False
    joint_scatter: bool = False
    half_panel: bool = False


@dataclass(frozen=True)
class SiTUExpertSchedule:
    """Independent partner tiles and K stages for uniform expert groups.

    dx_panel is the column width of the reusable dX scratch. None uses
    the size heuristic. Zero keeps the full expert dX and separate combine.
    half_panel consumes each native 128-channel panel as two 64-channel
    GEMMs for both down and dX. Packed weight and scale layouts stay intact.
    reverse_x packs the gate/up dW partner in reverse CTA index order so
    the GEMM starts with the most recently packed experts.
    strips_wide uses separate 16-value dX and 8-value dW strips. For
    hidden route gradients, wide_route fuses a 16-value route dot into
    the adjoint without writing a full FP32 hidden gradient. At H128
    it shares the projected values with the SiTU derivative in registers.
    paired computes both derivatives per 128-channel panel for H128
    or optimizer-prepared directional H256. It uses a 32-row tile for
    hidden routing with 16-point rotations. paired_wide also uses
    256-bit loads when both sources are sufficiently aligned. paired_fma
    uses that layout with corrected FP32 divisions and a signed-zero-safe
    MS-EDEN reciprocal path for square H128 weights. paired_stream adds
    L2 evict-first hints to that derivative and the FP32 scatter source.
    paired_panel keeps the scatter hint and consumes 32 MiB hidden gradient
    panels at D768 E128 H128 with 1024 or 2048 slots per expert. Other
    H128 capacities use paired_stream. Directional D1024 E100 H256 consumes
    10–20 MiB panels at 512, 1024, 1536 and 2048 slots per expert, with
    paired_wide arithmetic and a full-size fallback at other capacities.
    BF16 dY stays reusable for the following token transpose.
    down_peaks batches independent maxima. packed_gather uses vectorized
    scale loads on the native split path. Both apply only to hidden routing.
    partner_fusion groups the two operand packs at the down projection,
    gate/up projection or both. It requires H128, RHT16 and packed scales.
    Partial backward uses separate packs when only one operand is needed.
    down_panel limits the expanded BF16 output width before reduction.
    Zero uses a single GEMM. Positive widths support square H128 or row
    H256 weights with hidden route gradients and RHT16.
    scatter_input writes packed inputs directly into the expert slots of
    a full, balanced permutation with the same policies and D divisible by 256.
    With square H128 or published directional H256 weights, x_tile and
    z_tile also accept 64x32x128 and 64x64x256 (slots, channels, threads)
    for joint gradient packs.
    dy_tile accepts 64x64x256 for the RHT16 token gather with square weights.
    64x64x128_stripe64 sweeps 64 channels across the entire routed pool.
    64x64x128_parallel reads FP32 dY on two streams for the E32 top-four
    D512 8K case. BF16 and partial gradients retain the serial path.
    The fma gate corrects the FP32 reciprocal and up division explicitly.
    wide_down uses two wider TMA store buffers per consumer on H128 panels.
    The register gate shares a 1x16 activation group within four lanes.
    grouped_scales assigns four lanes per route for one warp-wide store.
    scatter_dy directly writes dY and its final scales to balanced slots.
    It requires scatter_input, a 64-slot Z tile and a native split adjoint.
    weights_first packs both weight banks before the input scatter so
    that they can reuse cache lines from the dynamic peak scan.
    overlap_scan chooses the first bank (gate or down) to scan and pack.
    With dynamic scales the _cta suffix publishes the remaining maxima
    from the mixed grid, saving the separate second reduction.
    The _stream suffix uses that same reduction and requests early
    L2 eviction of each BF16 weight after its last packing load.
    Dynamic weights mix the second scan with the first pack. Fixed weights
    pack both banks with the X scan. Empty leaves packing separate.
    joint_scatter mixes the last pack with grouped token scatter on
    dynamic _cta or _stream schedules after both factors are known.
    compact_cta scans all three operands together and mixes both packs
    with scatter for E32 D512 H128 top-four at 4096 local tokens.
    joint_cta scans all banks, publishes their maxima and packs all
    operands in three launches. local_cta moves the final reduction into
    each pack block for two launches. Their _stream variants evict BF16
    weights after their last load. All four retain both weight layouts.
    parallel_cta and parallel_stream launch the gate product on the caller
    stream while the down bank is packed on a private stream.
    """

    adjoint: str = "wide_refine"
    gate: str = "tma"
    z_tile: str = "16x16"
    down_tile: str = "16x16"
    gu_tile: str = "16x16"
    x_tile: str = "32x16"
    dy_tile: str = "32x16"
    pack_scales: bool = True
    dw_k128: bool = False
    dx_k128: bool = False
    down_k128: bool = False
    dx_panel: int | None = None
    reverse_x: bool = False
    down_peaks: bool = False
    packed_gather: bool = False
    partner_fusion: str = "none"
    scatter_input: bool = False
    down_panel: int = 0
    weights_first: bool = False
    grouped_scales: bool = False
    scatter_dy: bool = False
    overlap_scan: str = ""
    wide_down: bool = False
    joint_scatter: bool = False
    half_panel: bool = False

    def plan(
        self,
        *,
        rotation_size=128,
        square_weights=False,
        graph_cast=False,
        fixed_weight_scale=False,
        save_tokens=False,
    ):
        if type(self.scatter_input) is not bool:
            raise ValueError("Expected a boolean scatter_input")
        if type(self.grouped_scales) is not bool or (
            self.grouped_scales and not self.scatter_input
        ):
            raise ValueError("grouped_scales requires scatter_input")
        if type(self.weights_first) is not bool or (
            self.weights_first and not self.scatter_input
        ):
            raise ValueError("weights_first requires scatter_input")
        if (
            self.overlap_scan
            not in (
                "",
                "gate",
                "down",
                "gate_cta",
                "down_cta",
                "compact_cta",
                *_JOINT_BANKS,
                *_PARALLEL_BANKS,
                "gate_stream",
                "down_stream",
            )
            or (
                self.overlap_scan in ("compact_cta", *_JOINT_BANKS, *_PARALLEL_BANKS)
                and not self.joint_scatter
            )
            or (fixed_weight_scale and self.overlap_scan.endswith(("_cta", "_stream")))
            or (
                self.overlap_scan
                and (
                    not self.weights_first
                    or not square_weights
                    or rotation_size != 16
                    or self.adjoint not in ("strips", "strips_wide", *_PAIRED)
                )
            )
        ):
            raise ValueError(
                "overlap_scan requires square weights, weights_first and native split adjoints"
            )
        if type(self.joint_scatter) is not bool or (
            self.joint_scatter
            and (
                not self.grouped_scales
                or not self.overlap_scan.endswith(("_cta", "_stream"))
            )
        ):
            raise ValueError(
                "joint_scatter requires grouped scales and a block maximum schedule"
            )
        if self.partner_fusion not in ("none", "down", "gate_up", "both"):
            raise ValueError("Unknown partner fusion policy")
        if self.partner_fusion != "none" and (
            rotation_size != 16 or not self.pack_scales
        ):
            raise ValueError("Partner fusion requires RHT16 and packed scales")
        if type(self.packed_gather) is not bool:
            raise ValueError("Expected a boolean packed_gather")
        if type(self.down_peaks) is not bool:
            raise ValueError("Expected a boolean down_peaks")
        if type(self.reverse_x) is not bool:
            raise ValueError("Expected a boolean reverse_x")
        if self.adjoint not in (
            "strips",
            "strips_wide",
            *_PAIRED,
            "wide_route",
            "alternating",
            "wide_refine",
            "wide_bank",
        ):
            raise ValueError("Unsupported SiTU expert adjoint")
        if self.adjoint in ("paired_fma", "paired_stream", "paired_panel") and (
            not square_weights or rotation_size != 16
        ):
            raise ValueError(f"{self.adjoint} requires square weights and RHT16")
        if type(self.wide_down) is not bool or (
            self.wide_down and (not square_weights or not self.down_panel)
        ):
            raise ValueError("wide_down requires H128 square weights and down_panel")
        if type(self.half_panel) is not bool or (
            self.half_panel
            and (not square_weights or self.dx_panel != 128 or self.down_panel != 128)
        ):
            raise ValueError(
                "half_panel requires square weights and two 128-channel panels"
            )
        if self.gate not in ("pingpong", "tma", "register", "fma"):
            raise ValueError("Unsupported SiTU expert gate")
        reuse_x = self.x_tile if self.x_tile in _REUSE_TILES else ""
        reuse_z = self.z_tile if self.z_tile in _REUSE_TILES else ""
        if (reuse_x or reuse_z) and (
            not square_weights or rotation_size != 16 or not self.pack_scales
        ):
            raise ValueError(
                "64-slot packs require square weights, RHT16 and packed scales"
            )
        if type(self.scatter_dy) is not bool or (
            self.scatter_dy
            and (
                not self.scatter_input
                or not reuse_z
                or self.adjoint not in ("strips", "strips_wide", *_PAIRED)
            )
        ):
            raise ValueError(
                "scatter_dy requires scatter_input, a 64-slot Z tile and native split adjoint"
            )
        token_stripe = self.dy_tile == "64x64x128_stripe64"
        token_parallel = self.dy_tile == "64x64x128_parallel"
        if token_parallel and not self.scatter_dy:
            raise ValueError("Parallel dY requires scatter_dy")
        token_tile = self.dy_tile == "64x64x256" or token_stripe or token_parallel
        if token_tile and (not square_weights or rotation_size != 16):
            raise ValueError("64-slot token gather requires square weights and RHT16")
        return _ExpertPlan(
            token_tile=token_tile,
            save_tokens=save_tokens,
            token_stripe=token_stripe,
            token_parallel=token_parallel,
            scatter_dy=self.scatter_dy,
            reuse_x=reuse_x,
            reuse_z=reuse_z,
            graph_cast=graph_cast,
            scatter_input=self.scatter_input,
            overlap_scan=self.overlap_scan,
            down_panel=self.down_panel,
            wide_down=self.wide_down,
            half_panel=self.half_panel,
            joint_scatter=self.joint_scatter,
            weights_first=self.weights_first,
            grouped_scales=self.grouped_scales,
            fixed_weight_scale=fixed_weight_scale,
            rotation_size=rotation_size,
            down_peaks=self.down_peaks,
            packed_gather=self.packed_gather,
            partner_fusion=self.partner_fusion,
            square_weights=square_weights,
            paired_mode=self.adjoint if self.adjoint in _PAIRED else "",
            wide_route=self.adjoint == "wide_route",
            joint_round=True,
            joint_peaks=True,
            batch_draws=True,
            linear_pack=True,
            gate_stripe=True,
            gate_staged=True,
            gate_path=self.gate,
            adjoint_path="wide_refine"
            if self.adjoint == "wide_route"
            else "strips_wide"
            if self.adjoint in _PAIRED
            else self.adjoint,
            z_tile="32x16" if reuse_z else self.z_tile,
            down_tile=self.down_tile,
            gu_tile=self.gu_tile,
            x_tile="32x16" if reuse_x else self.x_tile,
            dy_tile="32x16" if token_tile else self.dy_tile,
            pack_scales=self.pack_scales,
            dw_k128=self.dw_k128,
            dx_k128=self.dx_k128,
            down_k128=self.down_k128,
        )


def _capacity(ids):
    return (ids.shape[1] + 127) // 128 * 128


def _dx_panels(rows, width, routes):
    """Order aligned dX panels for the SM120 search, including full width."""
    # Keep small problems on a single GEMM. For larger expansions aim
    # for <=48 MiB of BF16 scratch while limiting repeated launches.
    if routes > 32 or rows * width * 2 <= 64 * 2**20:
        return (0,)
    candidates = tuple(
        width // parts for parts in range(2, 9) if width % (128 * parts) == 0
    )
    if not candidates:
        return (0,)
    seed = candidates[-1]
    for candidate in candidates:
        if rows * candidate * 2 <= 48 * 2**20:
            seed = candidate
            break
    return (seed, 0, *(p for p in candidates if p != seed))


def _layout(ids, inverse, d):
    e, c = ids.shape
    n, k = inverse.shape
    cs = _capacity(ids)
    if (
        min(n, d, e, c, k) <= 0
        or k > e
        or d % 128
        or max(e * cs * d, n * d, n * k) >= 2**31
    ):
        raise ValueError("Invalid grouped SiTU layout")
    _check_buffers(
        ids.device,
        [ids, inverse],
        [(ids.shape, torch.int64), (inverse.shape, torch.int64)],
    )
    return n, d, e, c, k, cs


@torch.library.custom_op(
    "rtx_experimental::situ_gather", mutates_args=(), device_types="cuda"
)
def _gather(
    q: Tensor, s: Tensor, r: Tensor, ids: Tensor, inverse: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.nvfp4_moe import Gather

    n, d, e, c, k, cs = _layout(ids, inverse, q.shape[1] * 2)
    _check_buffers(
        ids.device,
        [q, s, r],
        [
            ((n, d // 2), torch.uint8),
            ((n, d // 16), torch.float8_e4m3fn),
            ((n,), torch.float32),
        ],
    )
    if q.data_ptr() % 8:
        raise ValueError("Expected aligned SiTU token bytes")
    result = _gather_fake(q, s, r, ids, inverse)
    launch(
        Gather(n, c, e, k, True), cs, d, q, s, ids, inverse, *result[:2], r, *result[2:]
    )
    return result


@_gather.register_fake
def _gather_fake(q, s, r, ids, inverse):
    rows = ids.shape[0] * _capacity(ids)
    return (
        *_alloc(q, rows, q.shape[1] * 2),
        r.new_empty(rows),
        ids.new_empty(rows, dtype=torch.int32),
    )


@torch.library.custom_op(
    "rtx_experimental::situ_reduce", mutates_args=(), device_types="cuda"
)
def _reduce(
    x: Tensor, ids: Tensor, w: Tensor, inverse: Tensor, combine: bool
) -> Tensor:
    from .kernels.mxfp8_moe_token_reduce import compile_token_reduce

    n, d, e, c, k, cs = _layout(ids, inverse, x.shape[1])
    _check_buffers(
        ids.device, [x, w], [((e * cs, d), torch.bfloat16), (ids.shape, torch.float32)]
    )
    out = _reduce_fake(x, ids, w, inverse, combine)
    with torch.cuda.device(x.device):
        compile_token_reduce(n, d, e, c, k, 128, "combine" if combine else "dx", cs)(
            x, ids, inverse, w, x, out, w
        )
    return out


@_reduce.register_fake
def _reduce_fake(x, ids, w, inverse, combine):
    return x.new_empty(
        (inverse.shape[0], x.shape[1]),
        dtype=torch.float32 if combine else torch.bfloat16,
    )


@torch.library.custom_op(
    "rtx_experimental::situ_slot_grad", mutates_args=(), device_types="cuda"
)
def _slot_grad(
    dy: Tensor, out: Tensor, w: Tensor, index: Tensor, signs: Tensor | None
) -> list[Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_adjoint import SlotGradient

    n, d = dy.shape
    e, c = w.shape
    cs = _capacity(w)
    if min(n, d, e, c) <= 0 or d % 128 or max(n * d, e * cs * d) >= 2**31:
        raise ValueError("Invalid slot gradient extent")
    _check_buffers(
        dy.device,
        [dy, out, w, index],
        [
            ((n, d), torch.float32),
            ((e * cs, d), torch.bfloat16),
            ((e, c), torch.float32),
            ((e * cs,), torch.int32),
        ],
    )
    if signs is not None:
        _check_buffers(dy.device, [signs], [((128,), torch.float32)])
    result = _slot_grad_fake(dy, out, w, index, signs)
    extra = () if signs is None else (signs, *result[2:])
    launch(
        SlotGradient(c, cs, d, n, signs is not None),
        e * cs,
        d,
        dy,
        index,
        w,
        out,
        *result[:2],
        *extra,
    )
    return result


@_slot_grad.register_fake
def _slot_grad_fake(dy, out, w, index, signs):
    result = [torch.empty_like(out), torch.empty_like(w)]
    if signs is not None:
        result.extend(_alloc(out, *out.shape, True))
    return result


def _pad(x):
    extra = (-x.shape[0]) % 128
    return torch.nn.functional.pad(x, (0, 0, 0, extra)) if extra else x


def _check_rotation(rotation_size, route_gradient):
    if type(rotation_size) is not int or rotation_size not in (16, 32, 128):
        raise ValueError("Expected rotation_size of 16, 32 or 128")
    if rotation_size != 128 and route_gradient != "hidden":
        raise ValueError("Short rotations require hidden route gradients")


def _check_square_weights(enabled, h, rotation_size):
    if type(enabled) is not bool or (enabled and (h != 128 or rotation_size != 16)):
        raise ValueError("square_weights requires H128 and rotation_size=16")


def situ_eden_routed_experts(
    x,
    gate_up_weight,
    down_weight,
    route,
    *,
    schedule=SiTUExpertSchedule(),
    route_gradient="output",
    rotation_size=128,
    square_weights=False,
    fixed_weight_scale=False,
):
    """FP32 weighted combine. Supports BalancedRouting and ConstrainedRouting.

    Inputs and expert matrices are BF16. Each expert owns a padded multiple of
    128 rows. Unused slots never participate in the route weight gradient.

    "output" differentiates the rounded expert outputs. "hidden" approximates
    the route dot using the rotated NVFP4 hidden projection, shares its
    stochastic rounding across routes per token and applies weights to the
    SiTU operand of dW. This changes all backward estimates. Forward is identical.
    square_weights reuses 16x16 FP4 weight blocks in both directions.
    It keeps RHT16 for dW and omits the feature rotations for dX and dZ.
    fixed_weight_scale skips the global weight scan by using a fixed 2^-10
    outer scale. Both square tiles still select 4/6 scales dynamically.
    This is a different numerical policy. Above magnitude 1.75 the /4
    scale saturates and above 2.625 even the /6 scale saturates.
    With hidden routing, rotation_size selects the paired backward Hadamard
    length (16, 32 or 128). This is a numerical choice outside autotuning.
    """
    return _routed(
        x,
        gate_up_weight,
        down_weight,
        route,
        schedule=schedule,
        route_gradient=route_gradient,
        rotation_size=rotation_size,
        square_weights=square_weights,
        graph_cast=False,
        fixed_weight_scale=fixed_weight_scale,
    )


def _routed(
    x,
    gate_up_weight,
    down_weight,
    route,
    *,
    schedule,
    route_gradient,
    rotation_size,
    square_weights,
    graph_cast,
    fixed_weight_scale=False,
    weight_pack=(),
    norm_leaves=(None, None),
    save_tokens=False,
):
    from .moe import _validate

    if x.device.type not in ("cuda", "meta"):
        raise ValueError("SiTU-EDEN requires CUDA")
    if len(route) not in (3, 4):
        raise ValueError("Expected balanced or constrained routing metadata")
    ids, weights, inverse = route[:3]
    _validate(
        x,
        gate_up_weight,
        down_weight,
        ids,
        weights,
        inverse,
        variable_routes=len(route) == 4,
        prepared=bool(weight_pack),
    )
    n, d, e, _c, _k, cs = _layout(ids, inverse, x.shape[1])
    h = down_weight.shape[2]
    if h % 128 or max(e * cs * 2 * h, ((n + 127) // 128) * 128 * d) >= 2**31:
        raise ValueError("SiTU experts need H divisible by 128 and 32-bit offsets")
    if not isinstance(schedule, SiTUExpertSchedule):
        raise TypeError("Expected SiTUExpertSchedule")
    if schedule.overlap_scan == "compact_cta" and (n, d, e, _k) != (4096, 512, 32, 4):
        raise ValueError("compact_cta needs E32 D512 top-four with 4096 tokens")
    if route_gradient not in ("output", "hidden"):
        raise ValueError("Expected output or hidden route_gradient")
    if route_gradient == "hidden" and schedule.adjoint not in (
        "strips",
        "strips_wide",
        *_PAIRED,
        "wide_route",
        "wide_refine",
    ):
        raise ValueError(
            "Hidden routing supports strips, strips_wide, paired, paired_wide, paired_fma, paired_stream, paired_panel, wide_route or wide_refine"
        )
    if schedule.adjoint == "wide_route" and route_gradient != "hidden":
        raise ValueError("wide_route requires hidden route gradients")
    _check_rotation(rotation_size, route_gradient)
    _check_square_weights(square_weights, h, rotation_size)
    if type(fixed_weight_scale) is not bool or (
        fixed_weight_scale and not square_weights
    ):
        raise ValueError("Fixed weight factors require square weights")
    panel_layout = square_weights or (
        h == 256 and route_gradient == "hidden" and rotation_size == 16
    )
    if schedule.scatter_input and (
        not panel_layout
        or len(route) != 3
        or n * _k != e * cs
        or ids.shape[1] != cs
        or d % 256
        or n % 128
        or _k > 8
    ):
        raise ValueError(
            "scatter_input requires full balanced slots, H128 square or H256 hidden RHT16, K<=8, N%128=D%256=0"
        )
    # The internal square_weights plan bit also denotes ready-to-use dX
    # panels. Optimizer-published H256 banks have two independent 1x16 fits.
    directional = h == 256 and len(weight_pack) in (9, 14, 16)
    if directional and (
        not panel_layout
        or schedule.adjoint not in ("strips", "strips_wide", "paired", "paired_wide", "paired_panel")
        or schedule.dx_panel != 128
        or schedule.down_panel != 128
    ):
        raise ValueError("Directional H256 banks require hidden RHT16 derivatives and 128 panels")
    if (square_weights or directional) and not schedule.pack_scales:
        raise ValueError("Prepacked dX weights require packed scales")
    if schedule.adjoint in _PAIRED and (rotation_size != 16 or (h != 128 and not directional)):
        raise ValueError("paired requires H128 or directional H256 and rotation_size=16")
    if schedule.partner_fusion != "none" and h != 128:
        raise ValueError("Partner fusion requires H128")
    width = schedule.down_panel
    if schedule.half_panel and _k > 16:
        raise ValueError("half_panel supports at most 16 routes per token")
    if (
        type(width) is not int
        or width < 0
        or width % 128
        or (width and (not panel_layout or d % width or _k > 32))
    ):
        raise ValueError("Invalid down panel width")
    panel = schedule.dx_panel
    if panel is None:
        panel = _dx_panels(e * cs, d, _k)[0]
    if (
        type(panel) is not int
        or panel < 0
        or panel % 128
        or (panel and (d % panel or _k > 32))
    ):
        raise ValueError("Invalid dX panel width")
    return _SiTU.apply(
        _pad(x),
        gate_up_weight,
        down_weight,
        0.5,
        schedule.plan(
            rotation_size=rotation_size,
            square_weights=square_weights or directional,
            save_tokens=save_tokens,
            graph_cast=graph_cast,
            fixed_weight_scale=fixed_weight_scale,
        ),
        False,
        None,
        ids,
        weights,
        inverse,
        route_gradient,
        panel,
        schedule.reverse_x,
        *norm_leaves,
        *weight_pack,
    )


SHARED_SCHEDULE = SiTUSchedule(
    batch_draws=True,
    joint_round=True,
    joint_peaks=True,
    linear_pack=True,
    gate_stripe=True,
    gate_staged=True,
    gate_path="tma",
    adjoint_path="wide_refine",
    z_tile="16x16",
    down_tile="16x16",
    gu_tile="16x16",
    x_tile="16x16",
    dy_tile="16x16",
)


@torch.library.custom_op(
    "rtx_experimental::situ_token_dw", mutates_args=(), device_types="cuda"
)
def _token_dw(
    g: Tensor,
    index: Tensor,
    signs: Tensor,
    experts: int,
    cols: int,
    vpl: int,
    rotation_size: int = 128,
    token_tile: bool = False,
    token_stripe: bool = False,
) -> tuple[Tensor, Tensor]:
    """Fuse gathering unweighted token gradients with the dW transpose and RHT."""
    from .experimental_situ_eden import _TILES, _aligned
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare

    n, d = g.shape
    m = index.numel()
    _aligned(m, d)
    if (
        experts < 1
        or m % (128 * experts)
        or (cols, vpl) not in _TILES.values()
        or n * d >= 2**31
    ):
        raise ValueError("Invalid dW token gather")
    _check_buffers(
        g.device,
        [g, index, signs],
        [((n, d), torch.bfloat16), ((m,), torch.int32), ((128,), torch.float32)],
    )
    if g.data_ptr() % 16:
        g = g.clone()
    result = _token_dw_fake(g, index, signs, experts, cols, vpl)
    if token_stripe and not token_tile:
        raise ValueError("Channel stripes require a 64-slot token tile")
    if token_tile:
        from .kernels.situ_token_tile import TokenTile

        if rotation_size != 16 or (cols, vpl) != (32, 16) or not n:
            raise ValueError("Expected RHT16 token tile")
        op = TokenTile(
            d,
            m // experts,
            64,
            128 if token_stripe else 256,
            wide=g.data_ptr() % 32 == 0,
            stripe=64 if token_stripe else 0,
        )
    else:
        op = prepare(
            "token_dw",
            static_width=d if rotation_size == 16 else 0,
            cols=cols,
            vpl=vpl,
            segment=m // experts,
            rotation_size=rotation_size,
        )
    launch(
        op,
        m,
        d,
        g,
        signs,
        *result,
        index,
    )
    return result


@_token_dw.register_fake
def _token_dw_fake(
    g,
    index,
    signs,
    experts,
    cols,
    vpl,
    rotation_size=128,
    token_tile=False,
    token_stripe=False,
):
    return _alloc(g, experts * g.shape[1], index.shape[0] // experts, True)


@torch.library.custom_op(
    "rtx_experimental::situ_gradient_gather", mutates_args=(), device_types="cuda"
)
def _gradient_gather(
    q: Tensor, s: Tensor, index: Tensor, native: bool, packed: bool = False, row_major_input: bool = False
) -> tuple[Tensor, Tensor]:
    from .experimental_situ_eden import _aligned
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_adjoint import GatherGradient, PackedGather

    n, d = q.shape[0], q.shape[1] * 2
    m = index.numel()
    _aligned(n, d)
    _aligned(m, d)
    _check_buffers(
        q.device,
        [q, s, index],
        [
            ((n, d // 2), torch.uint8),
            ((n, d // 16), torch.float8_e4m3fn),
            ((m,), torch.int32),
        ],
    )
    if q.data_ptr() % 8:
        raise ValueError("Expected aligned gradient bytes")
    result = _gradient_gather_fake(q, s, index, native)
    op = (
        PackedGather(n, d)
        if packed and native and not row_major_input and d <= 2048 and s.data_ptr() % 4 == 0
        else GatherGradient(n, native, row_major_input)
    )
    launch(op, m, d, q, s, index, *result)
    return result


@_gradient_gather.register_fake
def _gradient_gather_fake(q, s, index, native, packed=False, row_major_input=False):
    return _alloc(q, index.shape[0], q.shape[1] * 2)


def _weighted_outer(scales, weights):
    # Bound the rotated weighted values from metadata alone. The positive
    # E4M3 codes are monotone. An FP4 value has magnitude <=6, Z has an
    # outer of 1/16 and the normalized RHT can amplify a peak by sqrt(128).
    # Reserve 12 for that gain and leave room for 4-grid scales. The paired
    # transpose multiplies the input factor by 32 when emitting its scales.
    peak = scales.view(torch.uint8).amax().view(torch.float8_e4m3fn).float()
    return (
        (peak * weights.abs().amax() * (6 * 12 / (16 * 4 * 448 * 32)))
        .clamp_min(1e-20)
        .reshape(1)
    )


@torch.library.custom_op(
    "rtx_experimental::situ_down_peaks", mutates_args=(), device_types="cuda"
)
def _down_peaks(x: Tensor, w: Tensor, z: Tensor, weights: Tensor) -> Tensor:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import DownPeaks

    _check_buffers(
        x.device,
        [x, w, z, weights],
        [
            (x.shape, torch.bfloat16),
            (w.shape, torch.bfloat16),
            (z.shape, torch.float8_e4m3fn),
            (weights.shape, torch.float32),
        ],
    )
    if (
        any(not t.numel() or t.numel() >= 2**31 for t in (x, w, z, weights))
        or x.numel() % 1024
        or w.numel() % 1024
        or z.numel() % 128
        or weights.numel() % 128
        or (x.data_ptr() | w.data_ptr()) % 16
        or z.data_ptr() % 4
    ):
        raise ValueError("Expected full aligned SiTU down scale tiles")
    if weights.data_ptr() % 16:
        weights = weights.clone()
    rows, cols = x.numel() // 256, w.numel() // 256
    out = _down_peaks_fake(x, w, z, weights)
    partial = out.new_empty(rows + cols + z.numel() // 128 + weights.numel() // 128)
    launch(
        DownPeaks(z.numel(), weights.numel()),
        rows,
        cols,
        x,
        w,
        z,
        weights,
        partial,
        out,
    )
    return out


@_down_peaks.register_fake
def _down_peaks_fake(x, w, z, weights):
    return x.new_empty(3, dtype=torch.float32)


def _hidden_down(dy, index, weights, w, z, r, pre, plan, nx, ng, nd, nr, inverse, *, collect_norm=False):
    """Use P = G @ W for dRoute and dZ. Apply weights to Z in the dW partner."""
    from .experimental_situ_eden import _geometry, _join, _join_pair, _prepare, _product

    e, c = weights.shape
    cs = _capacity(weights)
    g = _pad(dy)
    a = (index.numel() * g.shape[1]) // 16 if nd else 0
    b = g.numel() // 16 if nx or ng or nr else 0
    p = pre.numel() // 16
    coins, rw, rx, rgx, rgw = torch.rand(
        512 + a + b + p * (nx + ng), device=g.device, dtype=torch.float32
    ).split((512, a, b, p if nx else 0, p if ng else 0))
    sw, sx, sgx, sgw = coins.view(4, 128).unbind()
    weight = (
        torch.nn.functional.pad(weights, (0, cs - c)).flatten()
        if cs != c
        else weights.flatten()
    )
    dd = dr = buffers = None
    row_max = None
    partners = None
    native = plan.adjoint_path in ("strips", "strips_wide")
    # Only the token-axis dW product still uses sign draws in this recipe.
    row_rotation = 0 if plan.square_weights else plan.rotation_size
    scatter = plan.scatter_dy and e > 1 and nd and (nx or ng or nr)
    parallel = (
        scatter
        and plan.token_parallel
        and g.dtype == torch.float32
        and g.shape == (8192, 512)
        and (e, c) == (32, 1024)
        and inverse.shape == (8192, 4)
    )
    if parallel:
        # Both packs already round to BF16. Expose that boundary once so
        # Inductor can reuse a BF16 gradient from the residual branch.
        if plan.graph_cast:
            g = g.bfloat16()
        q_row, t_row, q, t = _parallel_dy(g, inverse, index, sw)
    elif nd and (nx or ng or nr):
        if scatter:
            if plan.graph_cast:
                g = g.bfloat16()
            q_row, t_row, *copy = _scatter_dy(
                g,
                inverse,
                plan.paired_mode in ("paired_stream", "paired_panel", "paired_direct")
                and nr
                and g.dtype == torch.float32,
            )
            if copy:
                g = copy[0]
        elif plan.graph_cast:
            # The layer's FP32 combine ends in BF16. Exposing the conversion
            # lets Inductor fold the upstream BF16 -> FP32 -> BF16 round trip.
            # The functional API accepts real FP32 gradients and benefits
            # from fusing the conversion with the row pack instead.
            g = g.bfloat16()
            q_row, t_row = _prepare(g, [sx], "dx", rotation_size=row_rotation)
        else:
            g, q_row, t_row = _row_and_cast(g, sx, row_rotation)
    else:
        g = g.bfloat16()
    if nd and not parallel:
        q, t = _token_dw(
            g,
            index,
            sw,
            e,
            *_geometry(plan.dy_tile, plan.dy_cols),
            rotation_size=plan.rotation_size,
            token_tile=plan.token_tile,
            token_stripe=plan.token_stripe,
        )
    if nd:
        if plan.down_peaks and (nx or ng or nr):
            row_max, dw_max, z_outer = _down_peaks(t_row, t, z[1], weight).split(1)
        else:
            dw_max = t.amax().float().reshape(1)
            z_outer = _weighted_outer(z[1], weight)
        if plan.square_weights and (nx or ng or nr):
            if row_max is None:
                row_max = t_row.amax().float().reshape(1)
            merged = _reuse_pack(
                [z[0], z[1], z_outer, sw, t, dw_max, rw.view_as(t), weight],
                [t_row, row_max, rx.view_as(t_row), w[2]]
                + ([inverse] if scatter else []),
                e,
                False,
                native,
                plan.reuse_z or plan.z_tile,
                False,
            )
            partners = [*merged[:4], *w[:2], *merged[4:]]
        elif plan.partner_fusion in ("down", "both") and (nx or ng or nr):
            if row_max is None:
                row_max = t_row.amax().float().reshape(1)
            partners = _join_pair(
                [z[0], z[1], z_outer, sw, t, dw_max, rw.view_as(t), weight],
                [*w, sx, t_row, row_max, rx.view_as(t_row)],
                e,
                "down_native" if native else "down_row",
                plan.z_tile,
                plan.down_tile,
            )
        partner, sb, sa, factors = (
            partners[:4]
            if partners is not None
            else _join(
                z[0],
                z[1],
                z_outer,
                sw,
                t,
                dw_max,
                rw.view_as(t),
                "partner_z",
                *_geometry(plan.z_tile, plan.transpose_cols),
                plan.pack_scales,
                e,
                weight,
                rotation_size=plan.rotation_size,
            )
        )
        dd = _product(
            q,
            partner,
            sa,
            sb,
            factors,
            [],
            "plain_norm" if collect_norm else "plain",
            plan.adjoint_warps,
            plan.dw_k128,
            e,
        )[0]
    if nx or ng or nr:
        # Rounding is shared by the routes of a token only along this axis.
        q, t = (
            (q_row, t_row)
            if nd
            else _prepare(g, [sx], "dx", rotation_size=row_rotation)
        )
        if plan.square_weights and not nd:
            partners = [None] * 4 + _reuse_one(w, t, rx, native)
        partner, sb, sa, factors = (
            partners[4:]
            if partners is not None
            else _join(
                *w,
                sx,
                t,
                row_max if row_max is not None else t.amax().float().reshape(1),
                rx.view_as(t),
                "partner_z" if native else "partner_down",
                *_geometry(plan.down_tile, plan.transpose_cols),
                plan.pack_scales,
                e,
                rotation_size=plan.rotation_size,
            )
        )
        if not scatter:
            q, sa = _gradient_gather(q, sa, index, native, plan.packed_gather)
        mode = (
            "adjoint_" + plan.adjoint_path if native else "adjoint_keep_v16_bank_refine"
        )
        if nr and plan.paired_mode:
            mode = "adjoint_" + plan.paired_mode
        if nr and plan.wide_route:
            mode = "adjoint_route16"
        aux = [r * weight, pre, sgx, sgw]
        if nr:
            aux.extend(z[:2])
        result = _product(
            q,
            partner,
            sa,
            sb,
            factors,
            aux,
            mode,
            plan.adjoint_warps,
            False,
            e,
            plan.rotation_size,
            plan.square_weights,
        )
        buffers = result[:4]
        if nr:
            part = result[4].view(e, cs, -1)[:, :c]
            dr = part.squeeze(-1) if part.shape[-1] == 1 else part.sum(-1)
    return dd, dr, buffers, rgx, rgw, sgx, sgw


@torch.library.custom_op(
    "rtx_experimental::situ_row_and_cast", mutates_args=(), device_types="cuda"
)
def _row_and_cast(
    g: Tensor, signs: Tensor, rotation_size: int = 128
) -> tuple[Tensor, Tensor, Tensor]:
    from .experimental_situ_eden import _aligned
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import CastRow

    n, d = g.shape
    _aligned(n, d)
    _check_buffers(
        g.device, [g, signs], [((n, d), torch.float32), ((128,), torch.float32)]
    )
    if g.data_ptr() % 16:
        g = g.clone()
    out = _row_and_cast_fake(g, signs)
    launch(CastRow(rotation_size), n, d, g, signs, *out)
    return out


@_row_and_cast.register_fake
def _row_and_cast_fake(g, signs, rotation_size=128):
    return (g.new_empty(g.shape, dtype=torch.bfloat16), *_alloc(g, *g.shape, True))


@torch.library.custom_op(
    "rtx_experimental::situ_panel_project", mutates_args=(), device_types="cuda"
)
def _panel_project(
    a: Tensor,
    b: Tensor,
    sa: Tensor,
    sb: Tensor,
    factors: Tensor,
    ids: Tensor,
    weights: Tensor,
    inverse: Tensor,
    panel: int,
    k128: bool,
    combine: bool,
    wide_down: bool = False,
) -> Tensor:
    """Alternate expert projection and token reduction on a single reusable BF16 panel."""
    return _project_panels(
        a, b, sa, sb, factors, ids, weights, inverse, panel, k128, combine, wide_down
    )


def _project_panels(
    a,
    b,
    sa,
    sb,
    factors,
    ids,
    weights,
    inverse,
    panel,
    k128,
    combine,
    wide_down,
    *,
    wide_dx=False,
    vector=4,
    lanes=32,
    threads=128,
    shared_dx=None,
    shared_output=None,
    residual=None,
):
    from .configs.nvfp4 import NVFP4Problem
    from .configs.pingpong import pingpong_config
    from .experimental_situ_eden import _aligned
    from .fp4 import _packed_fp4_view
    from .kernels.mxfp8_moe_token_reduce import compile_panel_reduce
    from .kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm

    if ids.shape[0] < 1:
        raise ValueError("Expected a positive expert count")
    n, d, e, c, k, cs = _layout(ids, inverse, b.shape[0] // ids.shape[0])
    h2 = a.shape[1] * 2
    _aligned(e * cs, h2)
    _aligned(e * d, h2)
    if wide_down and (not combine or h2 != 128):
        raise ValueError("wide_down requires an H128 down projection")
    if wide_dx and (combine or h2 != 256 or not k128):
        raise ValueError("wide_dx requires H128 dX with K128 tiles")
    if panel <= 0 or panel % 128 or d % panel or k > 32:
        raise ValueError("Invalid projection panel width")
    sf = torch.float8_e4m3fn
    _check_buffers(
        ids.device,
        [a, b, sa, sb, factors, weights],
        [
            ((e * cs, h2 // 2), torch.uint8),
            ((e * d, h2 // 2), torch.uint8),
            ((e * cs, h2 // 16), sf),
            ((e * d, h2 // 16), sf),
            ((2 if combine else e * cs,), torch.float32),
            ((e, c), torch.float32),
        ],
    )
    if any(x.data_ptr() % 16 for x in (a, b, sa, sb)):
        raise ValueError("Expected aligned panel operands")
    if (combine and shared_dx is not None) or (
        not combine and shared_output is not None
    ):
        raise ValueError("Shared branch must match the panel direction")
    if residual is not None:
        _check_buffers(ids.device, [residual], [((n, d), torch.bfloat16)])
        if (
            shared_output is None
            or vector not in (4, 8)
            or residual.data_ptr() % (2 * vector)
        ):
            raise ValueError("Expected aligned residual and shared output")
    shared = shared_output if combine else shared_dx
    if shared is not None:
        _check_buffers(ids.device, [shared], [((n, d), torch.bfloat16)])
        if vector not in (4, 8) or shared.data_ptr() % (2 * vector):
            raise ValueError("Expected aligned shared branch for panel reduction")
        result = torch.empty_like(shared)
    else:
        result = _panel_project_fake(
            a, b, sa, sb, factors, ids, weights, inverse, panel, k128, combine
        )
    # On the current stream a panel is consumed before the next GEMM
    # overwrites it. Only the final token result survives the operator.
    scratch = a.new_empty((e * cs, panel), dtype=torch.bfloat16)
    with torch.cuda.device(a.device):
        cfg = pingpong_config(fp4=True, tile_k=128 if k128 or h2 % 256 else 256)
        gemm = compile_nvfp4_grouped_gemm(
            NVFP4Problem(cs, panel, h2),
            cfg,
            experts=e,
            outer_factor_mode="pair" if combine else "expert_row",
            wide_panel=wide_down or wide_dx,
        )
        reduce = compile_panel_reduce(
            n,
            panel,
            e,
            c,
            k,
            cs,
            d,
            combine,
            vector=vector,
            lanes=lanes,
            threads=threads,
            add_shared=shared is not None,
            add_residual=residual is not None,
        )
        aq = _packed_fp4_view(a)
        bq = _packed_fp4_view(b).view(d // panel, e * panel, h2 // 2)
        a_scale = sa.view(e * cs // 128, h2 // 128, 1024)
        b_scale = sb.view(d // panel, e * panel // 128, h2 // 128, 1024)
        for j in range(d // panel):
            gemm(aq, bq[j], a_scale, b_scale[j], scratch, factors)
            reduce(
                scratch,
                ids,
                inverse,
                weights,
                scratch if shared is None else shared[:, j * panel : (j + 1) * panel],
                result[:, j * panel : (j + 1) * panel],
                weights
                if residual is None
                else residual[:, j * panel : (j + 1) * panel],
            )
    return result


@_panel_project.register_fake
def _panel_project_fake(
    a, b, sa, sb, factors, ids, weights, inverse, panel, k128, combine, wide_down=False
):
    return a.new_empty(
        (inverse.shape[0], b.shape[0] // ids.shape[0]),
        dtype=torch.float32 if combine else torch.bfloat16,
    )


@torch.library.custom_op(
    "rtx_experimental::situ_square_weights", mutates_args=(), device_types="cuda"
)
def _square_weights(
    x: torch.Tensor,
    outer: torch.Tensor,
    experts: int,
    gate: bool,
    native: bool,
    panel: int,
) -> list[torch.Tensor]:
    from .experimental_situ_eden import _aligned
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_square_weights import SquareWeights

    m, k = x.shape
    _aligned(m, k)
    _check_buffers(
        x.device, [x, outer], [(x.shape, torch.bfloat16), ((1,), torch.float32)]
    )
    if experts < 1 or m % (128 * experts) or (gate and m % (256 * experts)):
        raise ValueError("Invalid square weights")
    if panel and (panel < 128 or panel % 128 or (k if gate else m // experts) % panel):
        raise ValueError("Invalid square-weight panel")
    if x.data_ptr() % 16:
        x = x.clone()
    out = _square_weights_fake(x, outer, experts, gate, native, panel)
    launch(SquareWeights(m // experts, k, gate, native, panel), m, k, x, outer, *out)
    return out


@_square_weights.register_fake
def _square_weights_fake(x, outer, experts, gate, native, panel):
    m, k = x.shape
    return [*_alloc(x, m, k), *_alloc(x, experts * k, m // experts)]


@torch.library.custom_op(
    "rtx_experimental::situ_overlap_square", mutates_args=(), device_types="cuda"
)
def _overlap_square(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    dx: int,
    panel: int,
    first: bool,
    late: bool,
    chunk: int,
    compiled: bool,
    fixed: bool = False,
    block_max: bool = False,
    stream_input: bool = False,
    inverse: torch.Tensor | None = None,
    compact: bool = False,
    joint_mode: str = "",
    concurrent_gate: str = "",
) -> list[torch.Tensor]:
    from .experimental_situ_eden import _aligned
    from .fp4 import _check_sm12x
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import Peaks
    from .kernels.situ_overlap import (
        BlockMaxOverlap,
        CompactScan,
        FixedBanks,
        FixedSquareWeights,
        Overlap,
    )
    from .kernels.situ_square_weights import SquareWeights, StreamingSquareWeights

    _check_sm12x(x.device)
    e, d, h = w.shape
    n = x.shape[0]
    if concurrent_gate and (
        concurrent_gate not in ("tma", "register", "fma", "pingpong")
        or compact
        or joint_mode
        or inverse is None
        or not first
        or chunk != 2048
        or e <= 0
        or inverse.numel() % (128 * e)
    ):
        raise ValueError("Invalid parallel gate configuration")
    if joint_mode and (
        joint_mode not in ("local", "joint")
        or compact
        or inverse is None
        or chunk != 2048
        or not first
    ):
        raise ValueError("Invalid joint bank configuration")
    if compact and (
        inverse is None
        or inverse.shape != (4096, 4)
        or (n, e, d) != (4096, 32, 512)
        or not first
        or chunk != 2048
        or stream_input
    ):
        raise ValueError("Invalid compact_cta configuration")
    if inverse is not None:
        if (
            not block_max
            or inverse.ndim != 2
            or not 1 <= inverse.shape[1] <= 8
            or n * d * inverse.shape[1] >= 2**31
        ):
            raise ValueError("Invalid joint scatter layout")
        _check_buffers(x.device, [inverse], [((n, inverse.shape[1]), torch.int64)])
    if stream_input and not block_max:
        raise ValueError("Streaming weight reads require block maxima")
    if block_max and (fixed or not late):
        raise ValueError("Block maxima require a late token scan and dynamic weights")
    if h != 128 or d % 256 or chunk not in (1024, 2048):
        raise ValueError("Expected 256-aligned square H128 experts")
    _aligned(n, d)
    _aligned(e * 256, d)
    _check_buffers(
        x.device,
        [x, g, w],
        [
            ((n, d), torch.bfloat16),
            ((e, 256, d), torch.bfloat16),
            ((e, d, 128), torch.bfloat16),
        ],
    )
    for width in (dx, panel):
        if width and (width < 128 or width % 128 or d % width):
            raise ValueError("Invalid overlap panel width")
    x, g, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, g, w))
    out = _overlap_square_fake(
        x, g, w, dx, panel, first, late, chunk, compiled, inverse=inverse
    )
    extra = ()
    r, f = out[:2]
    peaks = Peaks(d, h, e * d, 0.5, compiled, True, e, fixed)
    if fixed:
        op = FixedBanks(
            FixedSquareWeights(256, d, True, True, dx),
            FixedSquareWeights(d, 128, False, True, panel),
            peaks,
            n,
            first,
            late,
        )
        p = f.new_empty(n)
    else:
        kernel = BlockMaxOverlap if block_max else Overlap
        scatter = ()
        if inverse is not None:
            from .kernels.situ_grouped_scatter import WarpScatter
            from .kernels.situ_overlap import ScatterOverlap

            kernel = CompactScan if compact else ScatterOverlap
            scatter = (WarpScatter(d, inverse.shape[1]),)
            if concurrent_gate:
                from .kernels.situ_overlap import GatePrefix

                kernel = GatePrefix
                scatter = ()
            elif joint_mode:
                from .kernels.situ_joint_banks import JointBanks

                kernel = JointBanks
                local = joint_mode == "local"
                scatter += (2048 if local else 1024, 16 if local else 8, local)
            extra = (inverse, *out[10:])
        weight_kernel = StreamingSquareWeights if stream_input else SquareWeights
        op = kernel(
            weight_kernel(256, d, True, True, dx),
            weight_kernel(d, 128, False, True, panel),
            peaks,
            n,
            first,
            late,
            chunk,
            *scatter,
        )
        size = op.first_count if block_max else n + 3 * op.n
        p = f.new_empty(op.partials if joint_mode else size)
    launch(op, n, d, x, g, w, r, f, p, f[1:2], *out[2:6], f[3:], *out[6:10], *extra)
    if concurrent_gate:
        from .experimental_ms_eden import _launch_paired
        from .experimental_situ_eden import _product

        aq, sa, eq, index = out[10:]
        launch(
            WarpScatter(d, inverse.shape[1]), n, d, x, f, r, inverse, aq, sa, eq, index
        )
        down_args = (w, f[3:], *out[6:10])

        def pack():
            launch(op.down, e * d, h, *down_args)

        def gate():
            out.extend(
                _product(
                    aq,
                    out[2],
                    sa,
                    out[3],
                    f[:2],
                    [eq],
                    "gate_" + concurrent_gate + "_row",
                    16,
                    experts=e,
                )
            )

        # Both consume the published scales. The next projection needs
        # both results, so join here even if the gate launch fails.
        _launch_paired(gate, pack, down_args, x.device, caller_first=True)
    return out


@_overlap_square.register_fake
def _overlap_square_fake(
    x,
    g,
    w,
    dx,
    panel,
    first,
    late,
    chunk,
    compiled,
    fixed=False,
    block_max=False,
    stream_input=False,
    inverse=None,
    compact=False,
    joint_mode="",
    concurrent_gate="",
):
    f = x.new_empty(4, dtype=torch.float32)
    r = f.new_empty(x.shape[0])
    scatter = _scatter_fake(x, f, r, inverse) if inverse is not None else ()
    out = [
        r,
        f,
        *_square_weights_fake(g.flatten(0, 1), f, g.shape[0], True, True, dx),
        *_square_weights_fake(w.flatten(0, 1), f, g.shape[0], False, True, panel),
        *scatter,
    ]
    if concurrent_gate:
        from .experimental_situ_eden import _product_fake

        out.extend(
            _product_fake(
                out[10],
                out[2],
                out[11],
                out[3],
                f[:2],
                [out[12]],
                "gate_" + concurrent_gate + "_row",
                16,
                experts=g.shape[0],
            )
        )
    return out


@torch.library.custom_op(
    "rtx_experimental::situ_reuse_pack", mutates_args=(), device_types="cuda"
)
def _reuse_pack(
    args: list[torch.Tensor],
    grad: list[torch.Tensor],
    experts: int,
    gate: bool,
    native: bool,
    tile: str,
    reverse: bool,
    token_index: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    from .experimental_situ_eden import _TILES, _aligned, _join_spec
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare
    from .kernels.situ_square_weights import ReusePack

    geometry = _REUSE_TILES.get(tile)
    if geometry:
        tile = "32x16"
    if len(args) != 7 + int(not gate) or len(grad) not in (4, 5) or tile not in _TILES:
        raise ValueError("Invalid square-weight operands")
    tmp, maximum, uniforms, f, *scatter = grad
    rows, groups = tmp.shape
    _aligned(rows, groups * 16)
    _check_buffers(
        args[0].device,
        grad[:4],
        [
            (tmp.shape, torch.bfloat16),
            ((1,), torch.float32),
            (tmp.shape, torch.float32),
            ((1,), torch.float32),
        ],
    )
    if tmp.data_ptr() % 8 or uniforms.data_ptr() % 16:
        raise ValueError("Unaligned square-weight scales")
    op, m, k, params, out = _join_spec(
        *args[:7],
        "partner_z",
        *_TILES[tile],
        True,
        experts,
        None if gate else args[7],
        0,
        reverse,
        16,
        token_index=token_index,
    )
    if token_index is not None:
        if not gate or scatter or not native:
            raise ValueError("Indexed dW needs the gate/up adjoint")
        params = (*params, token_index)
    routes = 0
    if scatter:
        inverse = scatter[0]
        routes = inverse.shape[1]
        if (
            not geometry
            or gate
            or not native
            or experts <= 1
            or not 1 <= routes <= 8
            or inverse.numel() != m
            or args[0].data_ptr() % 8
            or m * groups * 16 >= 2**31
        ):
            raise ValueError("Invalid dY scale scatter")
        _check_buffers(args[0].device, scatter, [((rows, routes), torch.int64)])
    dst = out[2].new_empty((m, groups) if scatter else tmp.shape)
    factors = f.new_empty(2)
    other = prepare(
        "partner_z" if native else "partner_down", *tmp.shape, pack_scales=True
    )
    if geometry and experts > 1 and args[0].data_ptr() % 8 == 0:
        from .kernels.situ_partner_tile import PartnerTile

        kernel = PartnerTile(op, other, *geometry, routes)
    else:
        kernel = ReusePack(op, other)
    launch(kernel, m, k, *params, *scatter, tmp, maximum, uniforms, dst, factors, f)
    return [*out, dst, factors]


@_reuse_pack.register_fake
def _reuse_pack_fake(args, grad, experts, gate, native, tile, reverse, token_index=None):
    from .experimental_situ_eden import _partner_buffers

    rows = args[0].shape[0] if token_index is None else token_index.numel()
    out = _partner_buffers(args[0], args[1], args[2], args[4], experts, rows)
    shape = (grad[4].numel(), grad[0].shape[1]) if len(grad) == 5 else grad[0].shape
    return [*out, out[2].new_empty(shape), grad[3].new_empty(2)]


def _reuse_one(weight, tmp, draws, native):
    """A partial backward may only need dX or the hidden projection."""
    from .experimental_situ_eden import _round

    scales, outer = _round(
        tmp, tmp.amax().float().reshape(1), draws.view_as(tmp), native, False
    )
    return [*weight[:2], scales, torch.cat((outer, weight[2]))]


@torch.library.custom_op(
    "rtx_experimental::situ_scatter", mutates_args=(), device_types="cuda"
)
def _scatter(
    x: Tensor, outer: Tensor, r: Tensor, inverse: Tensor, grouped_scales: bool = False
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """One destination per inverse slot. Only valid for balanced permutations."""
    return _scatter_impl(x, outer, r, inverse, grouped_scales, False)


@torch.library.custom_op("rtx_experimental::situ_scatter_saved", mutates_args=(), device_types="cuda")
def _scatter_saved(
    x: Tensor, outer: Tensor, r: Tensor, inverse: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _scatter_impl(x, outer, r, inverse, False, True)


@_scatter_saved.register_fake
def _scatter_saved_fake(x, outer, r, inverse):
    return (*_scatter_fake(x, outer, r, inverse), *_alloc(x, *x.shape))


def _scatter_impl(x, outer, r, inverse, grouped_scales, save_tokens):
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_scatter import Scatter

    n, d = x.shape
    k = inverse.shape[1]
    if min(n, d, k) < 1 or d % 256 or n % 128 or k > 8 or n * d * k >= 2**31:
        raise ValueError("Invalid scatter layout")
    _check_buffers(
        x.device,
        [x, outer, r, inverse],
        [
            ((n, d), torch.bfloat16),
            ((1,), torch.float32),
            ((n,), torch.float32),
            ((n, k), torch.int64),
        ],
    )
    if x.data_ptr() % 16:
        x = x.clone()
    if save_tokens:
        out = _scatter_saved_fake(x, outer, r, inverse)
    else:
        out = _scatter_fake(x, outer, r, inverse)
    if grouped_scales:
        from .kernels.situ_grouped_scatter import WarpScatter

        op = WarpScatter(d, k)
    else:
        op = Scatter(d, k, save_tokens)
    launch(op, n, d, x, outer, r, inverse, *out)
    return out


@_scatter.register_fake
def _scatter_fake(x, outer, r, inverse, grouped_scales=False):
    rows = inverse.numel()
    return (
        *_alloc(x, rows, x.shape[1]),
        r.new_empty(rows),
        inverse.new_empty(rows, dtype=torch.int32),
    )


@torch.library.custom_op(
    "rtx_experimental::situ_scatter_dy", mutates_args=(), device_types="cuda"
)
def _scatter_dy(g: Tensor, inverse: Tensor, stream_reads: bool = False) -> list[Tensor]:
    """Emit slot payloads and one unrounded BF16 scale per token block."""
    from .experimental_situ_eden import _aligned
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_scatter_dy import ScatterRow

    n, d = g.shape
    routes = inverse.shape[1]
    _aligned(n, d)
    if (
        g.dtype not in (torch.float32, torch.bfloat16)
        or not 1 <= routes <= 8
        or n * d * routes >= 2**31
    ):
        raise ValueError("Expected aligned dY and a full permutation")
    _check_buffers(
        g.device, [g, inverse], [(g.shape, g.dtype), ((n, routes), torch.int64)]
    )
    if g.data_ptr() % 16:
        g = g.clone()
    out = _scatter_dy_fake(g, inverse)
    cast = g.dtype == torch.float32
    launch(
        ScatterRow(d, routes, cast, stream_reads=cast and stream_reads),
        n,
        d,
        g,
        inverse,
        *out,
    )
    return out


@_scatter_dy.register_fake
def _scatter_dy_fake(g, inverse, stream_reads=False):
    n, d = g.shape
    out = [
        g.new_empty((inverse.numel(), d // 2), dtype=torch.uint8),
        g.new_empty((n, d // 16), dtype=torch.bfloat16),
    ]
    if g.dtype == torch.float32:
        out.append(g.new_empty(g.shape, dtype=torch.bfloat16))
    return out


@torch.library.custom_op(
    "rtx_experimental::situ_parallel_dy", mutates_args=(), device_types="cuda"
)
def _parallel_dy(
    g: Tensor, inverse: Tensor, index: Tensor, signs: Tensor
) -> list[Tensor]:
    """Pack a BF16 gradient or its FP32 promotion before both reductions."""
    from .experimental_ms_eden import _launch_paired
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_scatter_dy import ScatterRow
    from .kernels.situ_token_tile import TokenTile

    if g.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected BF16 or FP32 gradient")
    _check_buffers(
        g.device,
        [g, inverse, index, signs],
        [
            ((8192, 512), g.dtype),
            ((8192, 4), torch.int64),
            ((32768,), torch.int32),
            ((128,), torch.float32),
        ],
    )
    if g.data_ptr() % 32:
        g = g.clone()
    outputs = _parallel_dy_fake(g, inverse, index, signs)
    row, scales, dw, dw_scales = outputs

    def scatter():
        kernel = ScatterRow(512, 4, g.dtype == torch.float32)
        launch(kernel, 8192, 512, g, inverse, row, scales)

    def transpose():
        launch(
            TokenTile(512, 1024, 64, 128), 32768, 512, g, signs, dw, dw_scales, index
        )

    _launch_paired(scatter, transpose, (g, signs, index, dw, dw_scales), g.device)
    return outputs


@_parallel_dy.register_fake
def _parallel_dy_fake(g, inverse, index, signs):
    return [
        g.new_empty((inverse.numel(), g.shape[1] // 2), dtype=torch.uint8),
        g.new_empty((g.shape[0], g.shape[1] // 16), dtype=torch.bfloat16),
        *_token_dw_fake(g, index, signs, 32, 32, 16),
    ]
