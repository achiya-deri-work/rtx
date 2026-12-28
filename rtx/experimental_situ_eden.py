"""Opt-in dense NVFP4 SiTU with MS-EDEN gradients and 4/6 partners.

The forward saves packed operands and BF16 preactivations. All rotations
consume the decoded forward operands. Randomness belongs to the caller graph.
"""

from dataclasses import dataclass, fields

import torch

from .experimental_ms_eden_mlp import forward_config
from .fp4 import _check_sm12x, _packed_fp4_view
from .fp4_mlp import _validate

# Tile names encode transpose columns and consecutive values per lane.
_TILES = {
    f"{cols}x{vpl}": (cols, vpl)
    for cols in (8, 16, 32)
    for vpl in (4, 8, 16)
    if vpl <= cols
}


_JOINED = (
    "paired_join",
    "paired_wide",
    "paired_panel",
    "paired_evict",
    "paired_half",
    "paired_corrected",
)
_DW_TILES = {"64x64": (64, 64), "64x128": (64, 128)}
_SPLIT_DW = {
    f"{m}x{n}_split{parts}": ((m, n), parts)
    for m, n in ((64, 64), (64, 128), (128, 128))
    for parts in (2, 4, 8, 16)
}
_ROW_PACKS = (
    "input_row",
    "down_row",
    "linear_input_row",
    "linear_down_row",
    "linear_native_row",
    "gu_row",
    "linear_gu_row",
)
_FORWARD_PACKS = ("input", "down", *_ROW_PACKS)
_JOINT_TILES = {"64x32x128": (32, 128), "64x64x256": (64, 256), "64x64x128": (64, 128)}
_PACK_GRIDS = {
    f"{order}{w}": (w, order == "w") for w in (4, 2, 8, 16) for order in ("x", "w")
}
_NATIVE_GATES = (
    "gate_tma_row",
    "gate_pingpong_row",
    "gate_register_row",
    "gate_pairs_row",
    "gate_fma_row",
)
_GATES = ("gate", "gate_row", "gate_stripe_row", "gate_staged_row", *_NATIVE_GATES)
_PARTNERS = (
    "partner",
    "partner_dw",
    "partner_down",
    "partner_z",
    "partner_down_gu",
    "partner_z_gu",
)


def _geometry(tile, default_cols):
    return _TILES[tile] if tile else (default_cols, 4)


@dataclass(frozen=True)
class SiTUSchedule:
    """Choose dense GEMM epilogues and transpose tile widths.

    joint_round puts gradient rounding and partner rotation on one grid.
    batch_draws reserves disjoint uniform slices for all four full-gradient
    products. It changes the RNG sequence and stays explicit during tuning.
    Partial gradients keep independent draws. The wide adjoint uses 16
    values per lane. wide_bank changes the shared layout for those lanes.
    wide_refine shares an FP32 reciprocal with residual correction and
    pairs the two packed stores. gate_stripe uses four rows per warp in
    the 1x16 forward epilogue. linear_pack groups each warp's work into
    256 consecutive elements for ordinary packing or 16 consecutive scale
    bytes for native gate operands. down_k128 uses four K128
    stages for the down projection even when K256 is possible.
    gate_staged stages the gate scales and packs one full group per lane
    with the striped shared layout. The staged gate can instead consume
    native TMA scales with the regular warp layout ("tma") or two alternating
    groups of four warps ("pingpong", which sets its own warp count).
    The "register" path uses 16 warps with a warp-local 1x16 exchange.
    All native layouts interleave gate and up only inside the packed operand.
    joint_tile selects a 64-row transpose of both pairs during full
    backward. Partial gradients use the individual partner schedules.
    joint_peaks computes current-step row maxima and both GEMM scale pairs
    together for alpha 0, 0.5 and 1. With joint_round it also reduces the
    two derivative scale buffers together when both gradients are needed
    and the adjoint supplies no partial maxima. Delayed scaling keeps its
    own history.
    wide_max also emits warp maxima for scale finalization.
    strips uses a fixed ping-pong GEMM plus two independent 4-wide strips,
    overriding the fused derivative, warp count and exchange policy.
    strips_wide uses 16 values per lane for dX and eight for dW.
    paired computes both from one 32x128 derivative tile with RHT16.
    joint_dy prepares both RHT16 upstream operands together for full gradients.
    paired_join also derives both maxima during dY preparation and packs
    both backward partners of each projection together. Requires explicit
    tiles and native gate layout. Partial gradients use the paired path.
    The pairs gate coalesces BF16 training saves in the original 8x8 layout.
    paired_wide adds aligned 256-bit derivative reads to paired_join.
    paired_evict gives the last reads of dHidden and saved gate/up pairs
    lower L2 retention priority, preserving paired_wide arithmetic.
    paired_corrected adds the corrected FP32 SiTU divisions and a reciprocal
    refinement guard that admits signed zeros within a gradient block.
    paired_half uses the same reads with two equal token panels sharing
    FP32 scratch. Incomplete or misaligned panels fall back to paired_evict.
    paired_panel interleaves hidden GEMM and derivative using 32 MiB of
    FP32 scratch on aligned D768 H512 at 32K and 64K. Other shapes use
    paired_wide.

    The four partner tiles and dY transpose use "columns x values per lane"
    without spaces, e.g. "16x16". Empty entries inherit transpose_cols or
    dy_cols with the original four values per lane. pack_scales writes four
    stochastic codes per thread. dw_k128 and dx_k128 independently choose
    four 128-wide K stages for weight and input gradients when available.
    down_parallel forks the down dW GEMM after both gradient operands
    are packed and joins after the SiTU derivative. Only complete dense
    gradients use the fork. gu_parallel does the same for gate/up dW
    and dX after scale packing. Empty keeps the original serial launches.
    down_dw_tile and gu_dw_tile select smaller K128 output tiles for the
    respective weight gradient. Empty strings keep 128x128 and honor dw_k128.
    An explicit tile with suffix _split2, _split4, _split8 or _split16
    divides the token reduction into equal K128-aligned parts. FP32 partials
    change accumulation order and require 4 bytes per weight per split.
    """

    gate_warps: int = 16
    adjoint_warps: int = 16
    keep_derivative: bool = True
    row_restore: bool = True
    xor_exchange: bool = False
    wide_round: bool = False
    batch_draws: bool = False
    joint_round: bool = False
    transpose_cols: int = 8
    dy_cols: int = 8
    adjoint_path: str = "fused"
    z_tile: str = ""
    down_tile: str = ""
    gu_tile: str = ""
    x_tile: str = ""
    dy_tile: str = ""
    pack_scales: bool = False
    dw_k128: bool = False
    dx_k128: bool = False
    gate_stripe: bool = False
    down_dw_tile: str = ""
    gu_dw_tile: str = ""
    linear_pack: bool = False
    down_k128: bool = False
    gate_staged: bool = False
    gate_path: str = "standard"
    joint_peaks: bool = False
    joint_dy: bool = False
    joint_tile: str = ""
    # x4 packs X first with four warps per CTA. w4 starts at gate/up.
    joint_pack: str = ""
    down_parallel: str = ""
    gu_parallel: str = ""

    def __post_init__(self):
        if type(self.joint_pack) is not str or (
            self.joint_pack
            and (
                self.joint_pack not in _PACK_GRIDS
                or not self.joint_peaks
                or not self.linear_pack
                or self.gate_path == "standard"
            )
        ):
            raise ValueError(
                "Joint forward packing requires joint peaks and a native linear pack"
            )
        if any(
            type(w) is not int or w not in (4, 8, 16)
            for w in (self.gate_warps, self.adjoint_warps)
        ):
            raise ValueError("Expected 4, 8 or 16 MMA warps")
        if (
            type(self.keep_derivative) is not bool
            or type(self.row_restore) is not bool
            or type(self.xor_exchange) is not bool
            or type(self.wide_round) is not bool
            or type(self.batch_draws) is not bool
            or type(self.joint_round) is not bool
            or type(self.joint_peaks) is not bool
            or type(self.joint_dy) is not bool
            or type(self.dw_k128) is not bool
            or type(self.dx_k128) is not bool
            or type(self.gate_stripe) is not bool
            or type(self.linear_pack) is not bool
            or type(self.down_k128) is not bool
            or type(self.gate_staged) is not bool
            or (self.gate_staged and not self.gate_stripe)
            or self.gate_path
            not in ("standard", "tma", "pingpong", "register", "fma", "pairs")
            or (
                self.gate_path in ("register", "fma", "pairs") and self.gate_warps != 16
            )
            or (self.gate_path != "standard" and not self.gate_staged)
        ):
            raise ValueError("Invalid SiTU schedule")
        if any(
            type(v) is not int or v not in (8, 32)
            for v in (self.transpose_cols, self.dy_cols)
        ):
            raise ValueError("Use 8 or 32 transpose columns")
        for tile in (
            self.z_tile,
            self.down_tile,
            self.gu_tile,
            self.x_tile,
            self.dy_tile,
        ):
            if type(tile) is not str or (tile and tile not in _TILES):
                raise ValueError("Invalid SiTU preparation tile")
        for tile in (self.down_dw_tile, self.gu_dw_tile):
            if type(tile) is not str or (
                tile and tile not in _DW_TILES and tile not in _SPLIT_DW
            ):
                raise ValueError("Invalid SiTU dW tile")
        if type(self.pack_scales) is not bool or (
            self.pack_scales and not self.joint_round
        ):
            raise ValueError("Packed scales require joint rounding")
        if self.adjoint_path not in (
            "fused",
            "wide",
            "wide_bank",
            "wide_refine",
            "wide_max",
            "strips",
            "strips_wide",
            "paired",
            *_JOINED,
            "alternating",
        ):
            raise ValueError("Unknown SiTU adjoint path")
        if self.adjoint_path in _JOINED and not (
            self.joint_dy
            and self.joint_peaks
            and self.pack_scales
            and self.batch_draws
            and self.row_restore
            and self.gate_path != "standard"
            and self.z_tile
            and self.down_tile
            and self.gu_tile
            and self.x_tile
        ):
            raise ValueError(
                f"{self.adjoint_path} requires joint dY and peaks, batched draws, packed scales, row restore, native gate and four partner tiles"
            )
        for key, value, other in (
            ("down_parallel", self.down_parallel, "hidden_first"),
            ("gu_parallel", self.gu_parallel, "dx_first"),
        ):
            if (
                type(value) is not str
                or value not in ("", "dw_first", other)
                or (value and self.adjoint_path not in _JOINED)
            ):
                raise ValueError(f"{key} requires a joined dense RHT16 schedule")
        if type(self.joint_tile) is not str or (
            self.joint_tile
            and (
                self.joint_tile not in _JOINT_TILES or self.adjoint_path not in _JOINED
            )
        ):
            raise ValueError("joint_tile requires a joined RHT16 schedule")
        if self.adjoint_path == "wide_max" and not self.joint_round:
            raise ValueError("Partial maxima require joint rounding")
        if self.wide_round and self.joint_round:
            raise ValueError("Wide and joint rounding require separate schedules")


def _check_buffers(device, tensors, spec):
    if len(tensors) != len(spec):
        raise ValueError("Wrong number of SiTU buffers")
    for t, (shape, dtype) in zip(tensors, spec, strict=True):
        if (
            t.device != device
            or t.dtype != dtype
            or t.shape != shape
            or not t.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {shape} {dtype} buffer on {device}")


def _aligned(*dims):
    if any(d <= 0 or d % 128 for d in dims):
        raise ValueError("Expected full 128-wide tiles")
    if any(a * b >= 2**31 for i, a in enumerate(dims) for b in dims[i + 1 :]):
        raise ValueError("Expected 32-bit element indexing")


def _alloc(x, m, k, eden=False):
    return (
        x.new_empty((m, k // 2), dtype=torch.uint8),
        x.new_empty(
            (m, k // 16), dtype=torch.bfloat16 if eden else torch.float8_e4m3fn
        ),
    )


@torch.library.custom_op(
    "rtx_experimental::eden_dual_gradient", mutates_args=(), device_types="cuda"
)
def _dual_gradient(
    dy: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    rht128_threads: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernels.eden_dual_gradient import DualGradient, DualGradient128
    from .kernels.mxfp8_saved import launch

    _check_sm12x(dy.device)
    m, k = dy.shape
    _aligned(m, k)
    sign = ((128,), torch.float32)
    _check_buffers(dy.device, [dy, sx, sw], [((m, k), torch.bfloat16), sign, sign])
    if rht128_threads not in (0, 256, 512):
        raise ValueError("Expected RHT16 or a 256/512-thread RHT128 schedule")
    if rht128_threads:
        sx = sx if sx.data_ptr() % 16 == 0 else sx.clone()
        sw = sw if sw.data_ptr() % 16 == 0 else sw.clone()
    out = _dual_gradient_fake(dy, sx, sw)
    launch(
        DualGradient128(rht128_threads) if rht128_threads else DualGradient(),
        m,
        k,
        dy if dy.data_ptr() % 16 == 0 else dy.clone(),
        sx,
        sw,
        *out,
    )
    return out


@_dual_gradient.register_fake
def _dual_gradient_fake(dy, sx, sw, rht128_threads=0):
    m, k = dy.shape
    return (*_alloc(dy, m, k, True), *_alloc(dy, k, m, True))


@torch.library.custom_op(
    "rtx_experimental::situ_dual_peaks", mutates_args=(), device_types="cuda"
)
def _dual_peaks(
    dy: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor, zero_safe: bool = False
) -> list[torch.Tensor]:
    from .kernels.eden_dual_gradient import DualGradient, GuardedDualGradient
    from .kernels.mxfp8_saved import launch

    _check_sm12x(dy.device)
    m, k = dy.shape
    _aligned(m, k)
    sign = ((128,), torch.float32)
    _check_buffers(dy.device, [dy, sx, sw], [((m, k), torch.bfloat16), sign, sign])
    out = _dual_peaks_fake(dy, sx, sw)
    partial = out[-1].new_empty(2 * (m * k // 4096))
    launch(
        (GuardedDualGradient if zero_safe else DualGradient)(partials=True),
        m,
        k,
        dy if dy.data_ptr() % 16 == 0 else dy.clone(),
        sx,
        sw,
        *out[:4],
        partial,
        out[-1],
    )
    return out


@_dual_peaks.register_fake
def _dual_peaks_fake(dy, sx, sw, zero_safe=False):
    return [*_dual_gradient_fake(dy, sx, sw), sx.new_empty(2)]


@torch.library.custom_op(
    "rtx_experimental::situ_prepare", mutates_args=(), device_types="cuda"
)
def _prepare(
    src: torch.Tensor,
    args: list[torch.Tensor],
    mode: str,
    cols: int = 32,
    vpl: int = 4,
    experts: int = 1,
    rotation_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare

    _check_sm12x(src.device)
    m, k = src.shape
    if mode.startswith("partner"):
        k *= 2
    _aligned(m, k)
    if experts != 1:
        if experts < 1 or m % (128 * experts) or mode not in ("linear_gu_row", "dw"):
            raise ValueError(
                "Expected aligned expert-local gate packing or dY transpose"
            )
        if mode == "linear_gu_row" and m % (256 * experts):
            raise ValueError("Expected complete gate/up pairs per expert")
    scalar, signs = ((1,), torch.float32), ((128,), torch.float32)
    if mode in _FORWARD_PACKS:
        spec = [((m, k), torch.bfloat16), scalar, ((m,), torch.float32)]
    elif mode in _PARTNERS:
        # Validate the paired operand inside this operator. Its data dependency
        # also keeps both users of the random signs in the backward graph.
        paired = args[-1]
        if paired.ndim != 2 or paired.shape[1] * 2 != m:
            raise ValueError("RHT pair must share its reduction axis")
        spec = [
            ((m, k // 2), torch.uint8),
            ((m, k // 16), torch.float8_e4m3fn),
            scalar,
            signs,
            scalar,
            (paired.shape, torch.uint8),
        ]
    elif mode in ("dx", "dw"):
        spec = [((m, k), torch.bfloat16), signs]
    else:
        raise ValueError("Unknown SiTU preparation")
    _check_buffers(src.device, [src, *args], spec)
    q, s = _prepare_fake(src, args, mode, experts=experts)
    if mode in _FORWARD_PACKS:
        operands = (args[0], q, s, args[1])
    elif mode.startswith("partner"):
        operands = (*args[:3], q, s, args[3])
    else:
        operands = (args[0], q, s)
    if (
        (cols, vpl) not in _TILES.values()
        or (mode.startswith("partner") and src.data_ptr() % 4)
        or (vpl != 4 and not (mode == "dw" or mode.startswith("partner")))
    ):
        raise ValueError("Invalid transpose geometry or packed alignment")
    aligned = mode not in ("dx", "dw") or src.data_ptr() % 8 == 0
    if mode in ("linear_gu_row", "linear_native_row"):
        aligned = src.data_ptr() % 16 == 0
    launch(
        prepare(
            mode,
            cols=cols,
            aligned=aligned,
            vpl=vpl,
            segment=m // experts if experts > 1 else 0,
            rotation_size=rotation_size,
        ),
        m,
        k,
        src,
        *operands,
    )
    return q, s


@_prepare.register_fake
def _prepare_fake(src, args, mode, cols=32, vpl=4, experts=1, rotation_size=128):
    m, k = src.shape
    if mode.startswith("partner"):
        return _alloc(src, k * 2, m)
    if mode == "dw":
        return _alloc(src, k * experts, m // experts, True)
    return _alloc(src, m, k, mode == "dx")


@torch.library.custom_op(
    "rtx_experimental::situ_pack_grid", mutates_args=(), device_types="cuda"
)
def _pack_grid(
    x: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    r: torch.Tensor,
    ones: torch.Tensor,
    factors: torch.Tensor,
    grid: str,
) -> list[torch.Tensor]:
    from .kernels.eden_projection import DensePack, PairPack
    from .kernels.mxfp8_saved import launch

    _check_sm12x(x.device)
    m, k = x.shape
    o, h = down.shape
    _aligned(m, k)
    _aligned(2 * h, k)
    _aligned(o, h)
    if grid not in _PACK_GRIDS:
        raise ValueError("Unknown SiTU pack grid")
    _check_buffers(
        x.device,
        [x, gu, down, r, ones, factors],
        [
            ((m, k), torch.bfloat16),
            ((2 * h, k), torch.bfloat16),
            ((o, h), torch.bfloat16),
            ((m,), torch.float32),
            ((2 * h + o,), torch.float32),
            ((4,), torch.float32),
        ],
    )
    rg, rd = ones.split((2 * h, o))
    if any(t.data_ptr() % 16 for t in (x, gu, down)):
        return [
            *_prepare(x, [factors[:1], r], "linear_native_row"),
            *_prepare(gu, [factors[1:2], rg], "linear_gu_row"),
            *_prepare(down, [factors[3:], rd], "linear_down_row"),
        ]
    out = _pack_grid_fake(x, gu, down, r, ones, factors, grid)
    op = DensePack(PairPack(k, False), PairPack(h, False), *_PACK_GRIDS[grid])
    launch(op, m, o, x, gu, down, r, rg, rd, factors, *out)
    return out


@_pack_grid.register_fake
def _pack_grid_fake(x, gu, down, r, ones, factors, grid):
    return [v for mat in (x, gu, down) for v in _alloc(mat, *mat.shape)]


def _hidden_panel_rows(m, h, k, experts):
    """Qualified scratch sizes for the paired RHT16 adjoint."""
    if (k, h, experts) == (1024, 256, 100) and m in (51200, 102400, 153600, 204800):
        # 20 experts for the smaller capacities, 10 for the larger ones.
        # Keep 10–20 MiB of dHidden live without splitting a scale stripe.
        return m // (5 if m <= 102400 else 10)
    if k == 768:
        if experts == 128 and h == 128 and m in (131072, 262144):
            return 65536
        if experts == 1 and h == 512 and m in (32768, 65536):
            return 16384
    return 0


def _launch_hidden_panels(
    a, b, sa, sb, factors, aux, out, experts, rows, corrected, stream
):
    """Consume each FP32 panel before reusing its storage on the same stream."""
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_adjoint import (
        CorrectedDerivative,
        Derivative,
        compile_hidden,
    )

    m, h, k = a.size(0), b.size(0) // experts, a.size(1) * 2
    cap = m // experts
    routed = experts > 1
    if rows <= 0 or m % rows or rows % 128 or (routed and rows % cap):
        raise ValueError("Expected complete panels with unsplit experts")
    banks = rows // cap if routed else 1
    eq, pre, sx, sw = aux[:4]
    qx, tx, qw, tw = out[:4]
    fn = compile_hidden(rows // banks, h, k, experts=banks)
    dz = a.new_empty((rows, h), dtype=torch.float32)
    deriv = (CorrectedDerivative if corrected else Derivative)(
        "paired",
        32,
        threads=256,
        vpl=16,
        rotation_size=16,
        refine=True,
        wide_loads=True,
        capacity=cap,
        route_dot=routed,
        reuse_gate=routed,
        stream_reads=stream,
    )
    for start in range(0, m, rows):
        sl = slice(start, start + rows)
        wb = (start // cap) * h
        ws = slice(wb, wb + banks * h)
        fn(
            _packed_fp4_view(a[sl]),
            _packed_fp4_view(b[ws]),
            sa[sl].view(rows // 128, k // 128, 1024),
            sb[ws].view(banks * h // 128, k // 128, 1024),
            dz,
            factors,
        )
        if routed:
            # Each panel starts at a whole expert's scale and code stripe.
            extra = [
                qw[2 * wb : 2 * ws.stop],
                tw[2 * wb : 2 * ws.stop],
                out[4][sl],
                aux[4][sl],
                aux[5][sl],
            ]
        else:
            # Keep the full token stride in the transposed shared operand.
            extra = [qw.view(-1)[start // 2 :], tw.view(-1)[start // 16 :]]
        launch(deriv, rows, h, dz, eq[sl], pre[sl], sx, sw, qx[sl], tx[sl], *extra)


@torch.library.custom_op(
    "rtx_experimental::situ_product", mutates_args=(), device_types="cuda"
)
def _product(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    factors: torch.Tensor,
    aux: list[torch.Tensor],
    mode: str,
    warps: int,
    k128: bool = False,
    experts: int = 1,
    rotation_size: int = 128,
    reuse_gate: bool = False,
    save_pre: bool = True,
) -> list[torch.Tensor]:
    return _run_product(
        a,
        b,
        sa,
        sb,
        factors,
        aux,
        mode,
        warps,
        k128,
        experts,
        rotation_size,
        reuse_gate,
        save_pre,
    )


def _run_product(
    a,
    b,
    sa,
    sb,
    factors,
    aux,
    mode,
    warps,
    k128,
    experts,
    rotation_size,
    reuse_gate,
    save_pre,
    *,
    e32=False,
):
    from .configs.nvfp4 import NVFP4Problem
    from .kernels.nvfp4_gemm import compile_nvfp4_gemm
    from .kernels.situ_eden import compile_fused

    m, n, k = a.shape[0], b.shape[0], a.shape[1] * 2
    _check_sm12x(a.device)
    if experts < 1 or m % experts or n % experts:
        raise ValueError("Uneven expert operands")
    n //= experts
    _aligned(m, n, k)
    if m % (128 * experts) or b.numel() * 2 >= 2**31:
        raise ValueError("Invalid grouped SiTU extent")
    collect_norm = mode == "plain_norm"
    if collect_norm:
        if experts < 2:
            raise ValueError("Gradient norm fusion requires grouped experts")
        mode = "plain"
    panel_rows = 0
    half_panels = mode == "adjoint_paired_half"
    if half_panels:
        # Both panels must start at an MMA scale tile. Columns of dW keep
        # the stride of the original token axis across the two launches.
        if m % 256 == 0:
            panel_rows = m // 2
        mode = "adjoint_paired_evict"
    if mode == "adjoint_paired_panel":
        # Reuse the full validation and fallback semantics of the parent
        # schedule, including its behavior for unaligned saved activations.
        # Directional H256 panels must keep paired_wide's divisions.
        mode = "adjoint_paired_stream" if reuse_gate and n == 128 else "adjoint_paired_wide"
        if (experts > 1) == reuse_gate:
            panel_rows = _hidden_panel_rows(m, n, k, experts)
    direct_dw = mode == "adjoint_paired_direct"
    stream_reads = mode == "adjoint_paired_stream" or direct_dw
    corrected = mode == "adjoint_paired_fma" or stream_reads
    if corrected:
        if not reuse_gate or len(aux) != 6:
            raise ValueError("Expected square weights and hidden route gradients")
        # Same buffers and alignment fallback as the wide paired derivative.
        mode = "adjoint_paired_wide"
    elif mode in ("adjoint_paired_evict", "adjoint_paired_corrected"):
        if experts != 1 or reuse_gate or len(aux) != 4:
            raise ValueError("Expected a dense paired derivative")
        corrected = mode == "adjoint_paired_corrected"
        stream_reads = True
        mode = "adjoint_paired_wide"
    if experts != 1 and mode not in (
        "plain",
        "row_restore",
        "adjoint_strips",
        "adjoint_strips_wide",
        "adjoint_paired",
        "adjoint_paired_wide",
        "adjoint_route16",
        "adjoint_alternating",
        *_NATIVE_GATES,
        "adjoint_keep_v16_bank_refine",
        "adjoint_keep_v16_bank",
    ):
        raise ValueError("Unsupported grouped SiTU epilogue")
    if mode not in (
        *_GATES,
        "adjoint",
        "adjoint_keep",
        "adjoint_keep_xor",
        "adjoint_xor",
        "adjoint_strips",
        "adjoint_strips_wide",
        "adjoint_paired",
        "adjoint_paired_wide",
        "adjoint_route16",
        "adjoint_alternating",
        "adjoint_wide_corrected",
        *(
            base + suffix
            for base in ("adjoint", "adjoint_keep", "adjoint_keep_xor", "adjoint_xor")
            for suffix in ("_v16", "_v16_max", "_v16_bank", "_v16_bank_refine")
        ),
        "restore",
        "row_restore",
        "plain",
        "projection_wide",
        *_DW_TILES,
        *_SPLIT_DW,
    ) or warps not in (
        4,
        8,
        16,
    ):
        raise ValueError("Unknown SiTU epilogue or warp count")
    if mode in _GATES and n % 256 or mode.startswith("adjoint") and 2 * m * n >= 2**31:
        raise ValueError("Invalid SiTU epilogue extent")
    spec = [
        ((m, k // 2), torch.uint8),
        ((experts * n, k // 2), torch.uint8),
        ((m, k // 16), torch.float8_e4m3fn),
        ((experts * n, k // 16), torch.float8_e4m3fn),
        ((m if mode == "row_restore" else 2,), torch.float32),
    ]
    if mode not in ("plain", "projection_wide", "row_restore", *_DW_TILES, *_SPLIT_DW):
        spec.append(((m,), torch.float32))
    if mode.startswith("adjoint"):
        spec.extend(
            [
                ((m, 2 * n), torch.bfloat16),
                ((128,), torch.float32),
                ((128,), torch.float32),
            ]
        )
    route_dot = len(aux) == 6 and mode in (
        "adjoint_strips",
        "adjoint_strips_wide",
        "adjoint_paired",
        "adjoint_paired_wide",
        "adjoint_route16",
        "adjoint_keep_v16_bank_refine",
        "adjoint_keep_v16_bank",
    )
    if route_dot:
        spec.extend([((m, n // 2), torch.uint8), ((m, n // 16), torch.float8_e4m3fn)])
    _check_buffers(a.device, [a, b, sa, sb, factors, *aux], spec)
    # RHT16 H256 banks carry two independent 128-channel route partials.
    # Each CTA still owns one 128-channel tile and stays within one expert.
    directional = n == 256 and reuse_gate and mode in (
        "adjoint_strips", "adjoint_strips_wide", "adjoint_paired", "adjoint_paired_wide"
    )
    if reuse_gate and (
        not mode.startswith("adjoint")
        or rotation_size != 16
        or not (n == 128 or directional)
    ):
        raise ValueError("Expected compatible packed-weight adjoint")
    if mode in ("adjoint_paired", "adjoint_paired_wide") and (
        rotation_size != 16 or (route_dot and n != 128 and not directional)
    ):
        raise ValueError("Paired route gradients require RHT16 and H128 or directional H256")
    if mode == "adjoint_route16" and n == 128 and aux[1].data_ptr() % 16:
        raise ValueError("H128 route dot requires aligned SiTU pairs")
    if mode == "adjoint_route16" and (not route_dot or warps != 16):
        raise ValueError("Wide route dot requires route operands and 16 MMA warps")
    if (
        route_dot
        and mode
        in (
            "adjoint_route16",
            "adjoint_strips_wide",
            "adjoint_paired",
            "adjoint_paired_wide",
        )
        and aux[4].data_ptr() % 8
    ):
        raise ValueError("Wide route dot requires 8-byte aligned SiTU values")
    if any(t.data_ptr() % 16 for t in (a, b, sa, sb)):
        raise ValueError("Expected 16-byte aligned SiTU GEMM operands")
    if not save_pre and mode not in _NATIVE_GATES:
        raise ValueError("Only native inference gates can omit saved preactivations")
    out = _product_fake(
        a, b, sa, sb, factors, aux, "plain_norm" if collect_norm else mode,
        warps, experts=experts, save_pre=save_pre
    )
    with torch.cuda.device(a.device):
        if panel_rows and not aux[1].data_ptr() % 32 and not aux[2].data_ptr() % 16:
            _launch_hidden_panels(
                a,
                b,
                sa,
                sb,
                factors,
                aux,
                out,
                experts,
                panel_rows,
                corrected=not half_panels and (experts == 1 or corrected),
                stream=half_panels or (experts == 1 and m == 32768),
            )
            return out
        operands = (_packed_fp4_view(a), _packed_fp4_view(b), sa, sb)
        if mode == "adjoint_alternating":
            from .kernels.situ_eden_adjoint import compile_hidden

            compile_hidden(m // experts, n, k, True, experts)(
                *operands[:2],
                sa.view(m // 128, k // 128, 1024),
                sb.view(experts * n // 128, k // 128, 1024),
                out[0].view(m, n),
                (factors, *aux, *(t.view(-1) for t in out[1:])),
            )
        elif mode in (
            "adjoint_strips",
            "adjoint_strips_wide",
            "adjoint_paired",
            "adjoint_paired_wide",
        ):
            from .kernels.mxfp8_saved import launch
            from .kernels.situ_eden_adjoint import (
                CorrectedDerivative,
                Derivative,
                compile_hidden,
            )

            dz = a.new_empty((m, n), dtype=torch.float32)
            if e32:
                from .kernels.situ_e32 import compile_product

                hidden_fn = compile_product("hidden", m // experts)
            else:
                hidden_fn = compile_hidden(m // experts, n, k, experts=experts)
            hidden_fn(
                *operands[:2],
                sa.view(m // 128, k // 128, 1024),
                sb.view(experts * n // 128, k // 128, 1024),
                dz,
                factors,
            )
            wide = mode != "adjoint_strips"
            paired = (
                mode in ("adjoint_paired", "adjoint_paired_wide")
                and aux[1].data_ptr() % 16 == 0
            )
            if direct_dw and not paired:
                raise ValueError("Direct dW requires an aligned paired derivative")
            # Vectorize the aligned hidden and saved-pair reads. Unaligned
            # saved storage can still use the scalar version of the kernel.
            derivative = CorrectedDerivative if corrected and paired else Derivative
            sides = ("paired",) if paired else ("x", "w")
            for side in sides:
                vector = wide and side != "w" and aux[1].data_ptr() % 16 == 0
                width = 16 if vector else 8 if wide and side == "w" else 4
                launch(
                    derivative(
                        side,
                        32 if paired else width,
                        stream_reads=stream_reads and paired,
                        rotate_dw=not direct_dw,
                        threads=256 if paired else 128,
                        vpl=width,
                        rotation_size=rotation_size,
                        refine=vector,
                        wide_loads=paired
                        and mode == "adjoint_paired_wide"
                        and dz.data_ptr() % 32 == 0
                        and aux[1].data_ptr() % 32 == 0
                        and aux[2].data_ptr() % 16 == 0,
                        reuse_gate=reuse_gate,
                        capacity=m // experts if paired or experts > 1 else 0,
                        route_dot=route_dot and side != "w",
                    ),
                    m,
                    n,
                    dz,
                    *aux[:4],
                    *out,
                    *aux[4:],
                )
        elif mode in (
            "plain",
            "projection_wide",
            "row_restore",
            *_DW_TILES,
            *_SPLIT_DW,
        ):
            from .configs.pingpong import pingpong_config

            operands = (
                *operands[:2],
                sa.view(m // 128, k // 128, 1024),
                sb.view(experts * n // 128, k // 128, 1024),
            )
            cfg = pingpong_config(
                fp4=True, tile_k=256 if k % 256 == 0 and not k128 else 128
            )
            if mode in _SPLIT_DW:
                from .kernels.mxfp8_saved import launch
                from .kernels.situ_split_dw import FinishDW, compile_dw

                tile, parts = _SPLIT_DW[mode]
                _check_split_dw(m, n, k, parts)
                partial = factors.new_empty((parts, m, n))
                fn = compile_dw(m, n, k, tile, parts)
                fn(*operands, partial.view(-1, n), factors)
                launch(FinishDW(parts), m, n, partial, factors, out[0])
                return out
            if mode in _DW_TILES:
                from .kernels.situ_eden_adjoint import compile_small_dw

                fn = compile_small_dw(m, n, k, _DW_TILES[mode])
            elif mode == "projection_wide":
                from .kernels.nvfp4_gemm import compile_wide_projection

                fn = compile_wide_projection(NVFP4Problem(m, n, k), cfg)
            elif e32 and mode == "row_restore":
                from .kernels.situ_e32 import compile_product

                fn = compile_product("dx", m // experts)
            elif mode == "row_restore" or experts > 1:
                from .kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm

                fn = compile_nvfp4_grouped_gemm(
                    NVFP4Problem(m // experts, n, k),
                    cfg,
                    experts=experts,
                    outer_factor_mode="expert_row" if mode == "row_restore" else "pair",
                    collect_norm=collect_norm,
                )
            else:
                fn = compile_nvfp4_gemm(
                    NVFP4Problem(m, n, k), cfg, outer_factor_mode="pair"
                )
            if collect_norm:
                grad, partials = _split_gradient(out[0], m, n)
                fn(*operands, grad, (factors, partials))
            else:
                fn(*operands, out[0], factors)
        else:
            if mode in _NATIVE_GATES:
                operands = (
                    *operands[:2],
                    sa.view(m // 128, k // 128, 1024),
                    sb.view(experts * n // 128, k // 128, 1024),
                )
            if mode == "gate_pingpong_row":
                from .kernels.situ_eden_gate import compile_gate

                fn = compile_gate(m // experts, n, k, experts, save_pre)
            else:
                fn = compile_fused(
                    m // experts,
                    n,
                    k,
                    mode,
                    warps,
                    experts,
                    route_dot,
                    rotation_size,
                    reuse_gate,
                    save_pre,
                )
            dest = out[0].view(-1) if mode.startswith("adjoint") else out[0]
            extra = tuple(
                t.view(torch.uint8).view(-1) if t.element_size() == 1 else t.view(-1)
                for t in out[1:]
            )
            if route_dot:
                extra += tuple(t.view(torch.uint8).view(-1) for t in aux[4:])
                aux = aux[:4]
            fn(*operands, dest, (factors, *aux, *extra))
    return out


def _split_gradient(storage, rows, cols):
    # Keep both views of one functional output through AOTAutograd. Copies
    # and gradient accumulation break this association and disable reuse.
    size = rows * cols
    return storage[:size].view(rows, cols), storage[size:].view(torch.float32)


@_product.register_fake
def _product_fake(
    a,
    b,
    sa,
    sb,
    factors,
    aux,
    mode,
    warps,
    k128=False,
    experts=1,
    rotation_size=128,
    reuse_gate=False,
    save_pre=True,
):
    m, n = a.shape[0], b.shape[0] // experts
    if mode == "plain_norm":
        # Four FP32 warp sums per 128 x 128 BF16 output tile.
        return [a.new_empty(m * n + 2 * (m * n // 4096), dtype=torch.bfloat16)]
    if mode.startswith("adjoint"):
        out = [
            *_alloc(a, m, n * 2, True),
            *_alloc(a, experts * n * 2, m // experts, True),
        ]
        if len(aux) == 6:
            out.append(a.new_empty((m, n // 128), dtype=torch.float32))
        if mode.endswith("_max"):
            out.extend(
                a.new_empty(m * n // 16384 * warps, dtype=torch.float32)
                for _ in range(2)
            )
        return out
    out = a.new_empty((m, n) if save_pre else (1, 8), dtype=torch.bfloat16)
    if mode in _GATES:
        return [out, *_alloc(a, m, n // 2)]
    return [out]


@torch.library.custom_op(
    "rtx_experimental::situ_round", mutates_args=(), device_types="cuda"
)
def _round(
    tmp: torch.Tensor,
    maximum: torch.Tensor,
    uniforms: torch.Tensor,
    native: bool,
    wide: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .kernels.nvfp4_posthoc import PosthocScaleConfig, compile_posthoc_scales

    rows, groups = tmp.shape
    _aligned(rows, groups * 16)
    _check_buffers(
        tmp.device,
        [tmp, maximum, uniforms],
        [
            (tmp.shape, torch.bfloat16),
            ((1,), torch.float32),
            (tmp.shape, torch.float32),
        ],
    )
    if tmp.data_ptr() % 4:
        raise ValueError("Expected aligned temporary scale buffer")
    s, outer = _round_fake(tmp, maximum, uniforms, native, wide)
    with torch.cuda.device(tmp.device):
        fn = compile_posthoc_scales(
            *tmp.shape,
            PosthocScaleConfig(
                layout="mma128" if native else "row_major",
                threads=256 if wide else 128,
                blocks=8192 if wide else 1024,
            ),
        )
        fn(tmp.view(-1), maximum, uniforms.view(-1), s.view(-1), outer)
    return s, outer


@_round.register_fake
def _round_fake(tmp, maximum, uniforms, native, wide):
    return tmp.new_empty(tmp.shape, dtype=torch.float8_e4m3fn), tmp.new_empty(
        1, dtype=torch.float32
    )


@torch.library.custom_op(
    "rtx_experimental::situ_observe", mutates_args=(), device_types="cuda"
)
def _observe(
    x: torch.Tensor, r: torch.Tensor, f: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare

    _check_sm12x(x.device)
    m, k = x.shape
    _aligned(m, k)
    if mode not in _ROW_PACKS:
        raise ValueError("Delayed SiTU requires 1x16 scales")
    _check_buffers(
        x.device,
        [x, r, f],
        [(x.shape, torch.bfloat16), ((m,), torch.float32), ((1,), torch.float32)],
    )
    q, s, maxima = _observe_fake(x, r, f, mode)
    maxima.zero_()
    launch(
        prepare(mode + "_observe", aligned=x.data_ptr() % 16 == 0),
        m,
        k,
        x,
        f,
        q,
        s,
        r,
        maxima,
    )
    return q, s, maxima


@_observe.register_fake
def _observe_fake(x, r, f, mode):
    return (*_alloc(x, *x.shape), x.new_empty(256, dtype=torch.float32))


def _equalizer(x, alpha):
    if alpha == 0:
        return x.new_ones(x.shape[0], dtype=torch.float32)
    return x.abs().amax(1).float().clamp(2**-12, 2**12).pow(alpha)


@torch.library.custom_op(
    "rtx_experimental::situ_peaks", mutates_args=(), device_types="cuda"
)
def _peaks(
    x: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    alpha: float,
    compiled: bool,
    experts: int = 1,
    fixed_weight_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import Peaks

    _check_sm12x(x.device)
    m, k = x.shape
    o, h = down.shape
    _aligned(m, k)
    if experts < 1 or o % (128 * experts):
        raise ValueError("Invalid expert peak extent")
    _aligned(2 * h * experts, k)
    _aligned(o, h)
    _check_buffers(
        x.device,
        [x, gu, down],
        [
            ((m, k), torch.bfloat16),
            ((2 * h * experts, k), torch.bfloat16),
            ((o, h), torch.bfloat16),
        ],
    )
    if alpha not in (0.0, 0.5, 1.0):
        raise ValueError("Unsupported SiTU peak equalization")
    aligned = all(t.data_ptr() % 16 == 0 for t in (x, gu, down))
    r, ones, factors = _peaks_fake(
        x, gu, down, alpha, compiled, experts, fixed_weight_scale
    )
    op = Peaks(k, h, o, alpha, compiled, aligned, experts, fixed_weight_scale)
    partial = r.new_empty(m + op.weight_chunks)
    launch(
        op,
        m,
        k,
        x,
        gu,
        down,
        r,
        ones,
        partial,
        factors,
    )
    return r, ones, factors


@_peaks.register_fake
def _peaks_fake(x, gu, down, alpha, compiled, experts=1, fixed_weight_scale=False):
    return (
        x.new_empty(x.shape[0], dtype=torch.float32),
        x.new_empty(
            0 if fixed_weight_scale else gu.shape[0] + down.shape[0],
            dtype=torch.float32,
        ),
        x.new_empty(4, dtype=torch.float32),
    )


def _pack(x, r, mode="input"):
    # After row equalization the tile peak is bounded by the largest row
    # peak divided by its factor. Reserve headroom for the amax/4 candidate.
    peak = x.abs().amax(1).float()
    f = (peak / r).amax().clamp_min(1e-20).reshape(1) / 1536
    return (*_prepare(x, [f, r], mode), f)


def _partner(p, signs, paired, mode="partner", cols=32, vpl=4):
    q, s, f = p
    # A normalized RHT-128 can amplify the maximum by sqrt(128).
    # 32 also covers a decoded value at 6 times the largest E4M3
    # scale when targeting the amax/4 candidate.
    outer = f * 32
    return (*_prepare(q, [s, f, signs, outer, paired], mode, cols, vpl), outer)


@torch.library.custom_op(
    "rtx_experimental::situ_join", mutates_args=(), device_types="cuda"
)
def _join(
    q: torch.Tensor,
    s: torch.Tensor,
    f: torch.Tensor,
    signs: torch.Tensor,
    tmp: torch.Tensor,
    maximum: torch.Tensor,
    uniforms: torch.Tensor,
    mode: str,
    cols: int,
    vpl: int = 4,
    pack_scales: bool = False,
    experts: int = 1,
    route_weights: torch.Tensor | None = None,
    panel: int = 0,
    reverse: bool = False,
    rotation_size: int = 128,
) -> list[torch.Tensor]:
    from .kernels.mxfp8_saved import launch

    op, m, k, args, out = _join_spec(
        q,
        s,
        f,
        signs,
        tmp,
        maximum,
        uniforms,
        mode,
        cols,
        vpl,
        pack_scales,
        experts,
        route_weights,
        panel,
        reverse,
        rotation_size,
    )
    launch(op, m, k, *args)
    return out


def _join_spec(
    q,
    s,
    f,
    signs,
    tmp,
    maximum,
    uniforms,
    mode,
    cols,
    vpl,
    pack_scales,
    experts,
    route_weights,
    panel,
    reverse,
    rotation_size,
    *,
    seed_rounder=None,
    seed_words=2,
    token_index=None,
):
    """Validate one partner and bind its outputs for either launch shape."""
    from .kernels.situ_eden import prepare

    _check_sm12x(q.device)
    rows, k = q.shape[0], q.shape[1] * 2
    m = rows if token_index is None else token_index.numel()
    if token_index is not None:
        _aligned(rows, k)
        _check_buffers(q.device, [token_index], [((m,), torch.int32)])
        if mode != "partner_z" or route_weights is not None or m % rows or not 2 <= m // rows <= 8:
            raise ValueError("Expected full balanced input slots for the token-order partner")
    _aligned(m, k)
    _aligned(tmp.shape[0], m // max(experts, 1))
    # The RHT of the paired operand is expert-local. Rounding the other
    # operand is independent, and may happen before token-to-expert gather.
    if experts < 1 or m % (128 * experts) or tmp.shape[0] % 128:
        raise ValueError("Expected complete expert-local RHT blocks")
    if mode not in _PARTNERS or tmp.ndim != 2 or tmp.shape[1] != m // experts // 16:
        raise ValueError("Mismatched contraction for SiTU operands")
    scalar = ((1,), torch.float32)
    _check_buffers(
        q.device,
        [q, s, f, signs, tmp, maximum, uniforms],
        [
            ((rows, k // 2), torch.uint8),
            ((rows, k // 16), torch.float8_e4m3fn),
            scalar,
            ((128,), torch.float32),
            (tmp.shape, torch.bfloat16),
            scalar,
            (tmp.shape, torch.float32)
            if seed_rounder is None
            else ((seed_words,), torch.int32),
        ],
    )
    if (cols, vpl) not in _TILES.values() or q.data_ptr() % 4:
        raise ValueError("Expected aligned packed operand")
    if panel and (mode != "partner_z_gu" or panel < 128 or panel % 128 or k % panel):
        raise ValueError("Invalid gate/up dX panel")
    if route_weights is not None:
        if mode != "partner_z":
            raise ValueError("Only the dW partner may carry route weights")
        _check_buffers(q.device, [route_weights], [((m,), torch.float32)])
    out = _partner_buffers(q, s, f, tmp, experts, m)
    op = prepare(
        "weighted_z" if route_weights is not None else mode,
        *tmp.shape,
        cols,
        segment=m // experts if experts > 1 else 0,
        panel=panel,
        reverse=reverse,
        token_rows=rows if token_index is not None else 0,
        static_width=k
        if rotation_size == 16
        and mode in ("partner_z", "partner_down")
        and route_weights is None
        else 0,
        rotation_size=rotation_size,
        vpl=vpl,
        pack_scales=pack_scales
        and tmp.data_ptr() % 8 == 0
        and (seed_rounder is not None or uniforms.data_ptr() % 16 == 0),
    )
    if seed_rounder is not None:
        # A seed and optional counter replace the full uniform array.
        # Never let them reach a scalar or ordinary vector load.
        if not op.pack_scales:
            raise ValueError("Seeded partner rounding requires packed scales")
        op = seed_rounder(op)
    args = (
        q,
        s,
        f,
        signs,
        *out[:2],
        tmp,
        maximum,
        uniforms,
        *out[2:],
        *((route_weights,) if route_weights is not None else ()),
    )
    return op, m, k, args, out


@_join.register_fake
def _join_fake(
    q,
    s,
    f,
    signs,
    tmp,
    maximum,
    uniforms,
    mode,
    cols,
    vpl=4,
    pack_scales=False,
    experts=1,
    route_weights=None,
    panel=0,
    reverse=False,
    rotation_size=128,
):
    return _partner_buffers(q, s, f, tmp, experts, q.shape[0])


def _partner_buffers(q, s, f, tmp, experts, slots):
    return [
        *_alloc(q, q.shape[1] * 2 * experts, slots // experts),
        s.new_empty(tmp.shape),
        f.new_empty((2,)),
    ]


@torch.library.custom_op(
    "rtx_experimental::situ_join_pair", mutates_args=(), device_types="cuda"
)
def _join_pair(
    first: list[torch.Tensor],
    second: list[torch.Tensor],
    experts: int,
    kind: str,
    first_tile: str,
    second_tile: str,
    panel: int = 0,
    reverse: bool = False,
    joint_tile: str = "",
) -> list[torch.Tensor]:
    """Prepare grouped SiTU partners or two ordinary projection partners."""
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import JointPartners

    if joint_tile and (
        joint_tile not in _JOINT_TILES
        or kind not in ("projection", "gate_up")
        or experts != 1
        or panel
        or reverse
    ):
        raise ValueError("Expected dense joint_tile with no panels")
    down = kind in ("down_native", "down_row")
    projection = kind == "projection"
    if projection and (experts != 1 or panel or reverse):
        raise ValueError("Expected two dense projection partners")
    if (
        (not down and not projection and kind != "gate_up")
        or len(first) != 7 + int(down)
        or len(second) != 7
    ):
        raise ValueError("Expected two grouped SiTU partners")
    if (
        first[0].device != second[0].device
        or first_tile not in _TILES
        or second_tile not in _TILES
    ):
        raise ValueError("Invalid SiTU partner device or tile")
    a, m1, k1, args1, out1 = _join_spec(
        *first[:7],
        "partner_z" if down or projection else "partner_z_gu",
        *_TILES["16x16" if joint_tile else first_tile],
        True,
        experts,
        first[7] if down else None,
        panel,
        False,
        16,
    )
    b, m2, k2, args2, out2 = _join_spec(
        *second,
        "partner_down" if kind == "down_row" else "partner_z",
        *_TILES["16x16" if joint_tile else second_tile],
        True,
        experts,
        None,
        0,
        reverse,
        16,
    )
    if joint_tile and not (first[0].data_ptr() % 8 or second[0].data_ptr() % 8):
        from .kernels.situ_partner_tile import DenseJoint

        kernel = DenseJoint(a, b, m1, k1, m2, k2, *_JOINT_TILES[joint_tile])
    else:
        kernel = JointPartners(a, b, m1, k1, m2, k2)
    launch(kernel, m1, k1, *args1, *args2)
    return [*out1, *out2]


@_join_pair.register_fake
def _join_pair_fake(
    first,
    second,
    experts,
    kind,
    first_tile,
    second_tile,
    panel=0,
    reverse=False,
    joint_tile="",
):
    return [
        *_join_fake(*first[:7], "partner_z", 16, experts=experts),
        *_join_fake(*second, "partner_z", 16, experts=experts),
    ]


@torch.library.custom_op(
    "rtx_experimental::situ_gradient_peaks", mutates_args=(), device_types="cuda"
)
def _gradient_peaks(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import GradientPeaks

    _check_sm12x(x.device)
    _check_buffers(
        x.device, [x, w], [(x.shape, torch.bfloat16), (w.shape, torch.bfloat16)]
    )
    if (
        not x.numel()
        or w.numel() != x.numel()
        or x.numel() % 1024
        or x.numel() >= 2**31
        or (x.data_ptr() | w.data_ptr()) % 16
    ):
        raise ValueError("Expected aligned complete SiTU gradient scale tiles")
    groups = x.numel() // 256
    out = _gradient_peaks_fake(x, w)
    partial = out.new_empty(2 * groups)
    launch(GradientPeaks(), groups, 256, x, w, partial, out)
    return out


@_gradient_peaks.register_fake
def _gradient_peaks_fake(x, w):
    return x.new_empty(2, dtype=torch.float32)


def _primary_args(primary, path, k128):
    if path == "wide_corrected" and len(primary) == 9:
        return (*primary[:5], list(primary[5:]), "adjoint_wide_corrected", 16, False, 1, 128, False, True)
    if path == "wide_refine" and len(primary) == 9:
        return (*primary[:5], list(primary[5:]), "adjoint_keep_v16_bank_refine", 16, False, 1, 128, False, True)
    if path == "row_restore" and len(primary) == 5:
        return (*primary, [], path, 16, k128, 1, 16, False, True)
    if path not in _JOINED or len(primary) != 9:
        raise ValueError("Expected a joined dense SiTU product")
    mode = "adjoint_paired" if path == "paired_join" else "adjoint_" + path
    return (*primary[:5], list(primary[5:]), mode, 16, False, 1, 16, False, True)


@torch.library.custom_op(
    "rtx_experimental::situ_paired_products", mutates_args=(), device_types="cuda"
)
def _paired_products(
    primary: list[torch.Tensor],
    weight: list[torch.Tensor],
    path: str,
    dw_tile: str,
    primary_first: bool,
    k128: bool,
) -> list[torch.Tensor]:
    """Fork at the packed operand boundary, keeping output ownership on the caller."""
    from .experimental_direct_projection import _prepared
    from .experimental_ms_eden import _launch_paired

    if (
        len(weight) != 5
        or len(primary) not in (5, 9)
        or weight[0].device != primary[0].device
    ):
        raise ValueError("Expected a dense SiTU pair on one device")
    device = primary[0].device
    with torch.cuda.device(device):
        args = _primary_args(primary, path, k128)
        dw = weight[0].new_empty(
            (weight[0].shape[0], weight[1].shape[0]), dtype=torch.bfloat16
        )
        run_dw = _prepared(*weight, dw_tile, dw)
        result = [dw]

        def run_primary():
            result.extend(_run_product(*args))

        _launch_paired(
            run_primary, run_dw, (*weight, dw), device, caller_first=primary_first
        )
        return result


@_paired_products.register_fake
def _paired_products_fake(primary, weight, path, dw_tile, primary_first, k128):
    dw = weight[0].new_empty(
        (weight[0].shape[0], weight[1].shape[0]), dtype=torch.bfloat16
    )
    return [dw, *_product_fake(*_primary_args(primary, path, k128))]


def _backward_mm(
    grad,
    partner,
    signs,
    orientation,
    draws,
    plan,
    tile,
    mode="plain",
    *aux,
    maximum=None,
    experts=1,
    panel=0,
    route=None,
    reverse=False,
    prepared=None,
):
    cols, vpl = _geometry(tile, plan.transpose_cols)
    k128 = plan.dw_k128 if mode in ("plain", "plain_norm") else mode == "row_restore" and plan.dx_k128
    q, tmp, *partial = grad
    if plan.joint_round:
        uniforms = (
            torch.rand(tmp.shape, device=tmp.device, dtype=torch.float32)
            if draws is None
            else draws.view_as(tmp)
        )
        b, sb, sa, factors = (
            prepared
            if prepared is not None
            else _join(
                *partner,
                signs,
                tmp,
                maximum
                if maximum is not None
                else (partial[0] if partial else tmp).amax().float().reshape(1),
                uniforms,
                orientation,
                cols,
                vpl,
                plan.pack_scales,
                experts,
                panel=panel,
                reverse=reverse,
                rotation_size=getattr(plan, "rotation_size", 128),
            )
        )
        if mode == "row_restore":
            factors = (factors[0] * factors[1]) / aux[0]
            if panel:
                if plan.half_panel:
                    from .experimental_situ_panel import half_panel as _panel_project
                else:
                    from .experimental_situ_moe import _panel_project

                return [
                    _panel_project(q, b, sa, sb, factors, *route, panel, k128, False)
                ]
            aux = ()
        return _product(
            q,
            b,
            sa,
            sb,
            factors,
            list(aux),
            mode,
            plan.adjoint_warps,
            k128,
            experts,
            getattr(plan, "rotation_size", 128),
        )
    a = _finish(
        q,
        tmp,
        orientation in ("partner_dw", "partner_z", "partner_z_gu"),
        wide=plan.wide_round,
        draws=draws,
    )
    return _mm(
        a,
        _partner(partner, signs, q, orientation, cols, vpl),
        plan.adjoint_warps,
        mode,
        *aux,
        k128=k128,
    )


def _signs(x):
    return (2 * torch.randint(0, 2, (128,), device=x.device) - 1).float()


def _finish(q, tmp, native=False, *, wide=False, draws=None):
    uniforms = (
        torch.rand(tmp.shape, device=tmp.device, dtype=torch.float32)
        if draws is None
        else draws.view_as(tmp)
    )
    return (q, *_round(tmp, tmp.amax().float().reshape(1), uniforms, native, wide))


def _mm(a, b, warps, mode="plain", *aux, k128=False, factors=None, experts=1):
    if mode == "row_restore":
        factors = (a[2] * b[2]) / aux[0]
        aux = ()
    elif factors is None:
        factors = torch.cat((a[2], b[2]))
    return _product(
        a[0], b[0], a[1], b[1], factors, list(aux), mode, warps, k128, experts
    )


@dataclass(frozen=True)
class _DenseRotationPlan(SiTUSchedule):
    rotation_size: int = 16


@dataclass(frozen=True)
class _Dual128Plan(SiTUSchedule):
    """Optimizer-only RHT128 schedule. The public joint_dy flag remains RHT16."""

    rht128_threads: int = 256
    overlap_down: bool = False
    overlap_gu: bool = False
    prepare_dw: bool = False
    overlap_save: bool = False


_DENSE_FIELDS = tuple(f.name for f in fields(SiTUSchedule))


def _panel_order(t, experts, panel, block):
    parts = t.shape[0] // (experts * panel)
    return (
        t.view(experts, parts, panel // block, -1)
        .transpose(0, 1)
        .contiguous()
        .view_as(t)
    )


class _SiTU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        gu,
        down,
        alpha,
        plan,
        square,
        history,
        ids=None,
        weights=None,
        inverse=None,
        route_gradient="output",
        dx_panel=0,
        reverse_x=False,
        norm_gu=None,
        norm_down=None,
        *weight_pack,
    ):
        ctx.grouped = gu.ndim == 3
        ctx.save_tokens = (
            ctx.grouped
            and plan.save_tokens
            and ctx.needs_input_grad[1]
            and (not plan.scatter_input or plan.weights_first)
            and not plan.grouped_scales
            and not plan.joint_scatter
            and inverse.shape[1] > 1
        )
        ctx.hidden = route_gradient == "hidden"
        ctx.collect_norm = norm_gu is not None and norm_down is not None
        if ctx.collect_norm:
            ctx.norm_shape = down.shape
        ctx.dx_panel = dx_panel
        ctx.reverse_x = reverse_x
        experts = ctx.experts = gu.shape[0] if ctx.grouped else 1
        if ctx.grouped:
            gu, down = gu.flatten(0, 1), down.flatten(0, 1)
        suffix = "" if square else "_row"
        prefix = "linear_" if plan.linear_pack else ""
        factors = None
        shared_input = None
        gate_result = None
        if not ctx.grouped and len(weight_pack) in (6, 8):
            r, factors, gq, gs, wq, ws = weight_pack[:6]
            shared_input = weight_pack[6:] or None
            rg = rd = None
        elif not ctx.grouped and len(weight_pack) in (3, 5):
            # The routed branch computed the same detached equalizers.
            # A full scatter can also emit the dense token-order operand.
            if square or not plan.linear_pack or plan.gate_path == "standard":
                raise ValueError("Shared input requires a native row-scaled gate")
            r, ones, factors = weight_pack[:3]
            rg, rd = ones.split((gu.shape[0], down.shape[0]))
            if len(weight_pack) == 5:
                shared_input = weight_pack[3:]
        elif len(weight_pack) == 2:
            # Current row factors and four tensor factors supplied together.
            # Both weight layouts still have to be packed inside this forward.
            r, factors = weight_pack
            rg = rd = None
            weight_pack = ()
        elif len(weight_pack) in (14, 16, 17):
            if len(weight_pack) == 17:
                gate_result = weight_pack[14:]
                weight_pack = weight_pack[:14]
            # Both bank orientations and the token scatter were prepared
            # together using the optimizer's current weight summaries.
            r, factors, gq, gs, gt, gst, wq, ws, wt, wst = weight_pack[:10]
            rg = rd = None
        elif len(weight_pack) == 5:
            from ._frozen_situ import _input_factors

            outer, gq, gs, wq, ws = weight_pack
            r, factors = _input_factors(x, outer, torch.compiler.is_compiling())
            rg = rd = None
        elif weight_pack:
            from ._frozen_situ import _input_factors

            outer, gq, gs, gt, gst, wq, ws, wt, wst = weight_pack
            r, factors = _input_factors(x, outer, torch.compiler.is_compiling())
            rg = rd = None
        elif ctx.grouped and plan.overlap_scan:
            from .experimental_situ_moe import (
                _JOINT_BANKS,
                _PARALLEL_BANKS,
                _overlap_square,
            )

            extra = {}
            if plan.overlap_scan in _JOINT_BANKS:
                extra = {"joint_mode": plan.overlap_scan.split("_")[0]}
            elif plan.overlap_scan in _PARALLEL_BANKS:
                extra = {"concurrent_gate": plan.gate_path}
            elif plan.overlap_scan == "compact_cta":
                extra = {"compact": True}

            weight_pack = _overlap_square(
                x,
                gu.view(experts, -1, gu.shape[1]),
                down.view(experts, -1, down.shape[1]),
                dx_panel,
                plan.down_panel,
                plan.overlap_scan.startswith("gate") or bool(extra),
                True,
                2048,
                torch.compiler.is_compiling(),
                plan.fixed_weight_scale,
                plan.overlap_scan.endswith(("_cta", "_stream")),
                plan.overlap_scan.endswith("_stream"),
                inverse if plan.joint_scatter else None,
                **extra,
            )
            if plan.overlap_scan in _PARALLEL_BANKS:
                gate_result = weight_pack[14:]
                weight_pack = weight_pack[:14]
            r, factors, gq, gs, gt, gst, wq, ws, wt, wst = weight_pack[:10]
            rg = rd = None
        elif history is None and plan.joint_peaks and alpha in (0, 0.5, 1):
            fixed_weight_scale = ctx.grouped and getattr(
                plan, "fixed_weight_scale", False
            )
            r, ones, factors = _peaks(
                x,
                gu,
                down,
                float(alpha),
                torch.compiler.is_compiling(),
                experts,
                fixed_weight_scale,
            )
            if fixed_weight_scale:
                # Square packing consumes only the two tensor factors.
                rg = rd = None
            else:
                rg, rd = ones.split((gu.shape[0], down.shape[0]))
        else:
            r = _equalizer(x, alpha)
            rg, rd = r.new_ones(gu.shape[0]), r.new_ones(down.shape[0])
        ctx.joint_peaks = factors is not None
        native_gate = plan.gate_path != "standard"
        x_mode = prefix + "input" + suffix
        if ctx.grouped:
            x_mode = "linear_input_row"
        elif native_gate:
            x_mode = "linear_native_row" if plan.linear_pack else "down_row"
        inputs = (
            (x, r, x_mode),
            (
                gu,
                rg,
                prefix + ("gu" if native_gate else "input") + suffix,
            ),
            (down, rd, prefix + "down" + suffix),
        )
        square_weights = ctx.hidden and plan.square_weights
        if square_weights or (ctx.grouped and plan.scatter_input):
            from .experimental_situ_moe import _square_weights

            fx, fg, fz, fd = factors.split(1)
            # With large weights, consume the hot end of the reverse peak
            # scan before the expanded token scatter can evict it.
            if plan.scatter_input:
                from .experimental_situ_moe import _scatter

                if not plan.weights_first:
                    aq, sa, r, index = _scatter(x, fx, r, inverse, plan.grouped_scales)
            else:
                a = (*_prepare(x, [fx, r], x_mode), fx)
            if not square_weights and not weight_pack:
                gq, gs = _prepare(gu, [fg, rg], "linear_gu_row", experts=experts)
                wq, ws = _prepare(down, [fd, rd], "linear_down_row")
            elif not weight_pack:
                native = plan.adjoint_path in ("strips", "strips_wide")
                gq, gs, gt, gst = _square_weights(gu, fg, experts, True, True, dx_panel)
                wq, ws, wt, wst = _square_weights(
                    down, fd, experts, False, native, plan.down_panel
                )
            if plan.scatter_input:
                if len(weight_pack) in (14, 16):
                    aq, sa, r, index = weight_pack[10:14]
                    if ctx.save_tokens:
                        token_q, token_s = weight_pack[14:]
                elif ctx.save_tokens:
                    from .experimental_situ_moe import _scatter_saved

                    aq, sa, r, index, token_q, token_s = _scatter_saved(x, fx, r, inverse)
                elif plan.weights_first:
                    aq, sa, r, index = _scatter(x, fx, r, inverse, plan.grouped_scales)
                a = (aq, sa, fx)
            b, w = (gq, gs, fg), (wq, ws, fd)
        elif (not ctx.grouped and len(weight_pack) in (6, 8)) or (ctx.grouped and len(weight_pack) == 5):
            fx, fg, fz, fd = factors.split(1)
            a = (*(shared_input or _prepare(x, [fx, r], x_mode)), fx)
            b, w = (gq, gs, fg), (wq, ws, fd)
        elif shared_input is not None:
            fx, fg, fz, fd = factors.split(1)
            a = (*shared_input, fx)
            b = (*_prepare(gu, [fg, rg], inputs[1][2]), fg)
            w = (*_prepare(down, [fd, rd], inputs[2][2]), fd)
        elif factors is not None and not ctx.grouped and plan.joint_pack:
            fx, fg, fz, fd = factors.split(1)
            aq, sa, gq, gs, wq, ws = _pack_grid(
                x, gu, down, r, ones, factors, plan.joint_pack
            )
            a, b, w = (aq, sa, fx), (gq, gs, fg), (wq, ws, fd)
        elif factors is not None:
            fx, fg, fz, fd = factors.split(1)
            a, b, w = (
                (
                    *_prepare(
                        src,
                        [f, eq],
                        mode,
                        experts=experts if mode == "linear_gu_row" else 1,
                    ),
                    f,
                )
                for (src, eq, mode), f in zip(inputs, (fx, fg, fd), strict=True)
            )
        elif history is None:
            a, b, w = (_pack(*item) for item in inputs)
        else:
            # New storage for outer factors prevents later state updates
            # from changing any outstanding forward's backward operands.
            fs = (history.clamp_min(1e-20) / 1536).split(1)
            operands = []
            observed = []
            for i, (source, equalizer, mode) in enumerate(inputs):
                data, scales, partial = _observe(source, equalizer, fs[i], mode)
                operands.append((data, scales, fs[i]))
                observed.append(partial)
            a, b, w = operands
            peak = torch.stack(observed).amax(1)
            # Retain headroom on abrupt decreases and all-zero minibatches.
            next_peak = torch.where(
                peak > 0, torch.maximum(peak, history * 0.5), history
            )
            ctx.mark_non_differentiable(next_peak)
        if ctx.grouped and not plan.scatter_input:
            from .experimental_situ_moe import _gather

            n = inverse.shape[0]
            if ctx.save_tokens:
                # The fallback already owns a token-order, row-major input
                # before gathering into the padded expert scale tiles.
                token_q, token_s = a[:2]
            aq, sa, r, index = _gather(a[0][:n], a[1][:n], r[:n], ids, inverse)
            a = (aq, sa, a[2])
        gate = "gate_stripe" if plan.gate_stripe else "gate"
        if native_gate:
            gate = "gate_" + plan.gate_path
        elif plan.gate_staged:
            gate = "gate_staged"
        pre, q, s = (
            gate_result
            if gate_result is not None
            else _mm(
                a,
                b,
                plan.gate_warps,
                gate + suffix,
                r,
                experts=experts,
                factors=factors[:2] if factors is not None else None,
            )
        )
        z = (q, s, fz if factors is not None else r.new_full((1,), 1 / 16))
        ctx.plan = plan
        if ctx.grouped and plan.down_panel:
            if plan.half_panel:
                from .experimental_situ_panel import half_panel as _panel_project
            else:
                from .experimental_situ_moe import _panel_project

            if not square_weights:
                # Stage the down projection in panel order for forward.
                # Backward keeps the original packed 1x16 weights. Scales
                # move in whole 128-row tiles to preserve the MMA layout.
                wq = _panel_order(w[0], experts, plan.down_panel, 1)
                ws = _panel_order(w[1], experts, plan.down_panel, 128)
            out = _panel_project(
                q,
                wq,
                s,
                ws,
                factors[2:],
                ids,
                weights,
                inverse,
                plan.down_panel,
                plan.down_k128,
                True,
                plan.wide_down,
            )
        elif getattr(plan, "prepare_dw", False) and all(ctx.needs_input_grad[:3]):
            # Both dW operands depend on the same random signs as their
            # eventual gradients. Save them alongside the down projection.
            from .optim._shared import _save_partners

            signs = torch.rand(512, device=x.device, dtype=torch.float32)
            out, aq, sa, zq, sz = _save_partners(
                [*a, *z, signs, *w[:2], factors[2:]], plan.x_tile, plan.z_tile,
                plan.down_k128, plan.overlap_save,
            )
            ctx.save_for_backward(r, pre, aq, sa, a[2] * 32, *b, *w, zq, sz, z[2] * 32, signs)
            return out
        else:
            out = _mm(
                z,
                w,
                plan.gate_warps,
                k128=plan.down_k128,
                experts=experts,
                factors=factors[2:] if factors is not None else None,
            )[0]
        if ctx.grouped:
            from .experimental_situ_moe import _reduce

            if square_weights:
                # Only the backward layouts survive the forward call.
                b, w = (gt, gst, fg), (wt, wst, fd)
            if ctx.save_tokens:
                a = (token_q, token_s, a[2])
            ctx.save_for_backward(
                r,
                pre,
                *a,
                *b,
                *w,
                *z,
                ids,
                weights,
                inverse,
                None if ctx.hidden else out,
                index,
            )
            if plan.down_panel:
                return out
            return _reduce(out, ids, weights, inverse, True)
        ctx.save_for_backward(r, pre, *a, *b, *w, *z)
        if history is None:
            return out
        return out, next_peak

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, *unused):
        r, pre, *packed = ctx.saved_tensors
        a, b, w, z = packed[:3], packed[3:6], packed[6:9], packed[9:12]
        if ctx.grouped:
            from .experimental_situ_moe import _slot_grad

            ids, weights, inverse, out, index = packed[12:]
        nx, ng, nd = ctx.needs_input_grad[:3]
        experts = ctx.experts

        dy = dy.contiguous()
        dx = dg = dd = None
        if not ctx.grouped and nx and ng and nd and (
            getattr(ctx.plan, "overlap_down", False)
            or getattr(ctx.plan, "overlap_gu", False)
            or getattr(ctx.plan, "prepare_dw", False)
        ):
            from .optim._shared import shared_backward

            result = shared_backward(ctx.plan, dy, r, pre, a, b, w, z, *packed[12:])
            return result + (None,) * (len(ctx.needs_input_grad) - 3)
        joined = (
            not ctx.grouped and ctx.plan.adjoint_path in _JOINED and nx and ng and nd
        )
        if ctx.hidden:
            from .experimental_situ_moe import _hidden_down

            dd, dr, buffers, rgx, rgw, sgx, sgw = _hidden_down(
                dy,
                index,
                weights,
                w,
                z,
                r,
                pre,
                ctx.plan,
                nx,
                ng,
                nd,
                ctx.needs_input_grad[8],
                inverse,
                collect_norm=ctx.collect_norm,
            )
            if nx or ng:
                qx, tx, qw, tw = buffers
                peaks = []
        else:
            rotation_size = getattr(ctx.plan, "rotation_size", 128)
            batch = ctx.plan.batch_draws and nx and ng and nd
            rw = rx = rgx = rgw = None
            if batch:
                n = (out if ctx.grouped else dy).numel() // 16
                p = pre.numel() // 16
                draw = torch.rand(
                    512 + 2 * (n + p), device=dy.device, dtype=torch.float32
                )
                coin, rw, rx, rgx, rgw = draw.split((512, n, n, p, p))
                sw, sx, sgx, sgw = coin.view(4, 128).unbind(0)
            elif ctx.grouped:
                sw = _signs(dy) if nd else None
                sx = _signs(dy) if nx or ng else None
            if ctx.grouped:
                dy, dr, *rotated = _slot_grad(dy, out, weights, index, sx)
            threads = getattr(ctx.plan, "rht128_threads", 0)
            joint_dy = batch and not ctx.grouped and (ctx.plan.joint_dy or threads != 0)
            dx_max = dw_max = down_pair = None
            if joint_dy:
                if joined:
                    if ctx.plan.adjoint_path == "paired_corrected":
                        packed_dy = _dual_peaks(dy, sx, sw, True)
                    else:
                        packed_dy = _dual_peaks(dy, sx, sw)
                    row_q, row_t, col_q, col_t, grad_max = packed_dy
                    dx_max, dw_max = grad_max.split(1)
                    down_pair = _join_pair(
                        [*w, sx, row_t, dx_max, rx.view_as(row_t)],
                        [*z, sw, col_t, dw_max, rw.view_as(col_t)],
                        1,
                        "projection",
                        ctx.plan.down_tile,
                        ctx.plan.z_tile,
                        joint_tile=ctx.plan.joint_tile,
                    )
                else:
                    row_q, row_t, col_q, col_t = _dual_gradient(dy, sx, sw, threads)
                rotated = (row_q, row_t)
            parallel = joined and bool(ctx.plan.down_parallel)
            if parallel:
                xb, xsb, xsa, xf, wb, wsb, wsa, wf = down_pair
                tile = ctx.plan.down_dw_tile or (
                    "plain" if ctx.plan.dw_k128 or dy.shape[0] % 256 else "k256"
                )
                dd, qx, tx, qw, tw, *peaks = _paired_products(
                    [row_q, xb, xsa, xsb, xf, r, pre, sgx, sgw],
                    [col_q, wb, wsa, wsb, wf],
                    ctx.plan.adjoint_path,
                    tile,
                    ctx.plan.down_parallel == "hidden_first",
                    False,
                )
            if nd and not parallel:
                if not batch and not ctx.grouped:
                    sw = _signs(dy)
                dd = _backward_mm(
                    (col_q, col_t)
                    if joint_dy
                    else _prepare(
                        dy,
                        [sw],
                        "dw",
                        *_geometry(ctx.plan.dy_tile, ctx.plan.dy_cols),
                        experts,
                        rotation_size,
                    ),
                    z,
                    sw,
                    "partner_z",
                    rw,
                    ctx.plan,
                    ctx.plan.z_tile,
                    ctx.plan.down_dw_tile or "plain",
                    maximum=dw_max,
                    prepared=down_pair[4:] if down_pair is not None else None,
                    experts=experts,
                )[0]
            if (nx or ng) and not parallel:
                if not batch:
                    if not ctx.grouped:
                        sx = _signs(dy)
                    sgx, sgw = _signs(dy), _signs(dy)
                path = (
                    "paired"
                    if ctx.plan.adjoint_path == "paired_join"
                    else ctx.plan.adjoint_path
                )
                mode = ("adjoint_keep" if ctx.plan.keep_derivative else "adjoint") + (
                    "_xor" if ctx.plan.xor_exchange else ""
                )
                if path in (
                    "strips",
                    "strips_wide",
                    "paired",
                    *_JOINED,
                ):
                    mode = "adjoint_" + path
                elif path == "alternating":
                    mode = "adjoint_alternating"
                elif path == "wide_refine":
                    mode += "_v16_bank_refine"
                elif path == "wide_bank":
                    mode += "_v16_bank"
                elif path in ("wide", "wide_max"):
                    mode += "_v16_max" if path == "wide_max" else "_v16"
                qx, tx, qw, tw, *peaks = _backward_mm(
                    rotated
                    if ctx.grouped or joint_dy
                    else _prepare(dy, [sx], "dx", rotation_size=rotation_size),
                    w,
                    sx,
                    "partner_z"
                    if path
                    in (
                        "strips",
                        "strips_wide",
                        "paired",
                        *_JOINED,
                        "alternating",
                    )
                    else "partner_down",
                    rx,
                    ctx.plan,
                    ctx.plan.down_tile,
                    mode,
                    r,
                    pre,
                    sgx,
                    sgw,
                    maximum=dx_max,
                    prepared=down_pair[:4] if down_pair is not None else None,
                    experts=experts,
                )
        if nx or ng:
            indexed = ctx.save_tokens and ctx.plan.scatter_input and ctx.hidden and ctx.plan.square_weights and nx and ng
            if ctx.save_tokens and ng and not indexed:
                from .experimental_situ_moe import _gradient_gather

                # Restore only after the down adjoint releases its large scratch.
                a = (*_gradient_gather(a[0], a[1], index, True, ctx.plan.scatter_input,
                                        not ctx.plan.scatter_input), a[2])
            mx = mw = None
            if nx and ng and ctx.plan.joint_round and ctx.joint_peaks and not peaks:
                mx, mw = _gradient_peaks(tx, tw).split(1)
            partners = None
            if ctx.hidden and ctx.plan.square_weights and nx:
                from .experimental_situ_moe import _reuse_one, _reuse_pack

                if ng:
                    merged = _reuse_pack(
                        [*a, sgw, tw, mw, rgw.view_as(tw)],
                        [tx, mx, rgx.view_as(tx), b[2]],
                        experts,
                        True,
                        True,
                        ctx.plan.reuse_x or ctx.plan.x_tile,
                        ctx.reverse_x,
                        index if indexed else None,
                    )
                    partners = [*b[:2], *merged[4:], *merged[:4]]
                else:
                    partners = _reuse_one(b, tx, rgx, True)
            elif mx is not None and (
                (ctx.hidden and ctx.plan.partner_fusion in ("gate_up", "both"))
                or joined
            ):
                partners = _join_pair(
                    [*b, sgx, tx, mx, rgx.view_as(tx)],
                    [*a, sgw, tw, mw, rgw.view_as(tw)],
                    experts,
                    "gate_up",
                    ctx.plan.gu_tile,
                    ctx.plan.x_tile,
                    ctx.dx_panel,
                    ctx.reverse_x,
                    ctx.plan.joint_tile,
                )
            parallel_gu = joined and bool(ctx.plan.gu_parallel)
            if parallel_gu:
                xb, xsb, xsa, xf, wb, wsb, wsa, wf = partners
                restore = (xf[0] * xf[1]) / r
                tile = ctx.plan.gu_dw_tile or (
                    "plain" if ctx.plan.dw_k128 or dy.shape[0] % 256 else "k256"
                )
                dg, dx = _paired_products(
                    [qx, xb, xsa, xsb, restore],
                    [qw, wb, wsa, wsb, wf],
                    "row_restore",
                    tile,
                    ctx.plan.gu_parallel == "dx_first",
                    ctx.plan.dx_k128,
                )
            if nx and not parallel_gu:
                native = ctx.plan.row_restore
                orientation = "partner_dw" if native else "partner"
                if ctx.plan.gate_path != "standard":
                    orientation = "partner_z_gu" if native else "partner_down_gu"
                dx = _backward_mm(
                    (qx, tx, *peaks[:1]),
                    b,
                    sgx,
                    orientation,
                    rgx,
                    ctx.plan,
                    ctx.plan.gu_tile,
                    "row_restore" if native else "restore",
                    r,
                    experts=experts,
                    maximum=mx,
                    prepared=partners[:4] if partners is not None else None,
                    panel=ctx.dx_panel,
                    route=(ids, weights, inverse) if ctx.dx_panel else None,
                )[0]
            if ng and not parallel_gu:
                dg = _backward_mm(
                    (qw, tw, *peaks[1:]),
                    a,
                    sgw,
                    "partner_z" if ctx.plan.gate_path != "standard" else "partner_dw",
                    rgw,
                    ctx.plan,
                    ctx.plan.x_tile,
                    "plain_norm" if ctx.collect_norm else ctx.plan.gu_dw_tile or "plain",
                    experts=experts,
                    maximum=mw,
                    prepared=partners[4:] if partners is not None else None,
                    reverse=ctx.reverse_x,
                )[0]
        if ctx.grouped:
            if dx is not None:
                from .experimental_situ_moe import _pad, _reduce

                dx = _pad(
                    dx if ctx.dx_panel else _reduce(dx, ids, weights, inverse, False)
                )
            norm_gu = norm_down = None
            if ctx.collect_norm:
                _, width, hidden = ctx.norm_shape
                if dg is not None:
                    dg, norm_gu = _split_gradient(dg, experts * 2 * hidden, width)
                if dd is not None:
                    dd, norm_down = _split_gradient(dd, experts * width, hidden)
            if dg is not None:
                dg = dg.view(experts, -1, dg.shape[1])
            if dd is not None:
                dd = dd.view(experts, -1, dd.shape[1])
            result = (
                dx,
                dg,
                dd,
                None,
                None,
                None,
                None,
                None,
                dr,
                None,
                None,
                None,
                None,
            )
            if ctx.collect_norm:
                result += (norm_gu, norm_down)
            return result + (None,) * (len(ctx.needs_input_grad) - len(result))
        return (dx, dg, dd) + (None,) * (len(ctx.needs_input_grad) - 3)


def situ_eden(
    x,
    gate_up_weight,
    down_weight,
    *,
    alpha=0.5,
    warps=16,
    square=False,
    schedule=None,
    rotation_size=128,
):
    """Experimental SiTU with paired rotations and BF16 boundaries.

    rotation_size=16 shortens all four paired backward transforms. It is
    a numerical policy, independent of schedule search.
    Square shares the forward scale across 16 rows. False selects 1x16.
    Alpha controls detached row equalization. Warps selects the number of
    SM120 MMA warps. M, K, H and O must be positive multiples of 128.
    """
    flat, schedule = _arguments(
        x, gate_up_weight, down_weight, alpha, warps, square, schedule
    )
    if type(rotation_size) is not int or rotation_size not in (16, 128):
        raise ValueError("Expected rotation_size=16 or 128")
    if (schedule.adjoint_path == "paired" or schedule.joint_dy) and rotation_size != 16:
        raise ValueError("Paired derivative requires RHT16")
    if rotation_size == 16:
        if not (schedule.joint_round and schedule.batch_draws):
            raise ValueError("RHT16 needs joint rounding and batched draws")

        schedule = _DenseRotationPlan(
            **{key: getattr(schedule, key) for key in _DENSE_FIELDS}
        )
    out = _SiTU.apply(flat, gate_up_weight, down_weight, alpha, schedule, square, None)
    return out.view(*x.shape[:-1], down_weight.shape[0])


def _check_split_dw(m, n, k, parts):
    if k % (128 * parts) or m * n * parts >= 2**31:
        raise ValueError("Expected aligned split-K dW and int32 scratch offsets")


def _arguments(x, gate_up_weight, down_weight, alpha, warps, square, schedule):
    if down_weight.ndim != 2:
        raise ValueError("Expected down weight [O,H]")
    h = down_weight.shape[1]
    _validate(x, gate_up_weight, down_weight, forward_config(h))
    flat = x.view(-1, x.shape[-1])
    if any(d % 128 for d in (*flat.shape, *down_weight.shape)):
        raise ValueError("Expected M, K, H and O divisible by 128")
    if (
        max(
            flat.numel(),
            gate_up_weight.numel(),
            down_weight.numel(),
            flat.shape[0] * max(2 * h, down_weight.shape[0]),
        )
        >= 2**31
    ):
        raise ValueError("SiTU indexing requires tensors smaller than 2**31 elements")
    if not 0 <= alpha <= 1 or warps not in (4, 8, 16):
        raise ValueError("Expected alpha in [0,1] and 4, 8 or 16 MMA warps")
    if type(square) is not bool:
        raise ValueError("Expected a boolean square policy")
    if schedule is None:
        schedule = SiTUSchedule(warps, warps)
    if not isinstance(schedule, SiTUSchedule):
        raise TypeError("Expected SiTUSchedule")
    for name, weight in (
        (schedule.down_dw_tile, down_weight),
        (schedule.gu_dw_tile, gate_up_weight),
    ):
        if name in _SPLIT_DW:
            _check_split_dw(
                weight.shape[0], weight.shape[1], flat.shape[0], _SPLIT_DW[name][1]
            )
    if square and schedule.gate_stripe:
        raise ValueError("Striped gate requires 1x16 scaling")
    if square and schedule.linear_pack:
        raise ValueError("Linear packing requires 1x16 scaling")
    return flat, schedule


class DelayedSiTU(torch.nn.Module):
    """One-step delayed forward amax for one dense layer. Calibrate before capture.

    Pass representative inputs and weights once to seed the history. Parameters
    stay with their owner. Training calls advance history, eval uses it read-only.
    Use separate instances per layer and serialize their buffers with the model.
    """

    @torch.no_grad()
    def __init__(self, x, gate_up_weight, down_weight, *, alpha=0.5, schedule=None):
        super().__init__()
        flat, self.schedule = _arguments(
            x, gate_up_weight, down_weight, alpha, 16, False, schedule
        )
        if self.schedule.joint_dy or self.schedule.adjoint_path == "paired":
            raise ValueError("Delayed SiTU requires an RHT128 schedule")
        self.alpha = alpha
        self.dims = (x.shape[-1], *down_weight.shape)
        peak = (flat.abs().amax(1).float() / _equalizer(flat, alpha)).amax()
        init = torch.stack(
            (
                peak,
                gate_up_weight.abs().amax().float(),
                down_weight.abs().amax().float(),
            )
        )
        self.register_buffer(
            "history", torch.where(init > 0, init, torch.ones_like(init))
        )

    def forward(self, x, gate_up_weight, down_weight):
        flat, plan = _arguments(
            x, gate_up_weight, down_weight, self.alpha, 16, False, self.schedule
        )
        if (
            self.dims != (x.shape[-1], *down_weight.shape)
            or self.history.device != x.device
            or self.history.dtype != torch.float32
        ):
            raise ValueError(
                "Delayed SiTU requires matching dimensions and FP32 history on the input device"
            )
        out, observed = _SiTU.apply(
            flat, gate_up_weight, down_weight, self.alpha, plan, False, self.history
        )
        if self.training:
            self.history.copy_(observed)
        return out.view(*x.shape[:-1], down_weight.shape[0])
