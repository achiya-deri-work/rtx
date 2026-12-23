"""Opt-in dense NVFP4 SiTU with MS-EDEN gradients and 4/6 partners.

The forward saves packed operands and BF16 preactivations. All rotations
consume the decoded forward operands. Randomness belongs to the caller graph.
"""

from dataclasses import dataclass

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


_DW_TILES = {"64x64": (64, 64), "64x128": (64, 128)}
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
_NATIVE_GATES = ("gate_tma_row", "gate_pingpong_row")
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
    Both layouts interleave gate and up only inside the packed operand.
    joint_peaks computes current-step row maxima and both GEMM scale pairs
    together for alpha 0, 0.5 and 1. With joint_round it also reduces the
    two derivative scale buffers together when both gradients are needed
    and the adjoint supplies no partial maxima. Delayed scaling keeps its
    own history.
    wide_max also emits warp maxima for scale finalization.
    strips uses a fixed ping-pong GEMM plus two independent 4-wide strips,
    overriding the fused derivative, warp count and exchange policy.

    The four partner tiles and dY transpose use "columns x values per lane"
    without spaces, e.g. "16x16". Empty entries inherit transpose_cols or
    dy_cols with the original four values per lane. pack_scales writes four
    stochastic codes per thread. dw_k128 and dx_k128 independently choose
    four 128-wide K stages for weight and input gradients when available.
    down_dw_tile and gu_dw_tile select smaller K128 output tiles for the
    respective weight gradient. Empty strings keep 128x128 and honor dw_k128.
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

    def __post_init__(self):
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
            or type(self.dw_k128) is not bool
            or type(self.dx_k128) is not bool
            or type(self.gate_stripe) is not bool
            or type(self.linear_pack) is not bool
            or type(self.down_k128) is not bool
            or type(self.gate_staged) is not bool
            or (self.gate_staged and not self.gate_stripe)
            or self.gate_path not in ("standard", "tma", "pingpong")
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
            if type(tile) is not str or (tile and tile not in _DW_TILES):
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
        ):
            raise ValueError("Unknown SiTU adjoint path")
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
    "rtx_experimental::situ_prepare", mutates_args=(), device_types="cuda"
)
def _prepare(
    src: torch.Tensor, args: list[torch.Tensor], mode: str, cols: int = 32, vpl: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare

    _check_sm12x(src.device)
    m, k = src.shape
    if mode.startswith("partner"):
        k *= 2
    _aligned(m, k)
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
    q, s = _prepare_fake(src, args, mode)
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
    launch(prepare(mode, cols=cols, aligned=aligned, vpl=vpl), m, k, src, *operands)
    return q, s


@_prepare.register_fake
def _prepare_fake(src, args, mode, cols=32, vpl=4):
    m, k = src.shape
    if mode.startswith("partner"):
        return _alloc(src, k * 2, m)
    if mode == "dw":
        return _alloc(src, k, m, True)
    return _alloc(src, m, k, mode == "dx")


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
) -> list[torch.Tensor]:
    from .configs.nvfp4 import NVFP4Problem
    from .kernels.nvfp4_gemm import compile_nvfp4_gemm
    from .kernels.situ_eden import compile_fused

    m, n, k = a.shape[0], b.shape[0], a.shape[1] * 2
    _check_sm12x(a.device)
    _aligned(m, n, k)
    if mode not in (
        *_GATES,
        "adjoint",
        "adjoint_keep",
        "adjoint_keep_xor",
        "adjoint_xor",
        "adjoint_strips",
        *(
            base + suffix
            for base in ("adjoint", "adjoint_keep", "adjoint_keep_xor", "adjoint_xor")
            for suffix in ("_v16", "_v16_max", "_v16_bank", "_v16_bank_refine")
        ),
        "restore",
        "row_restore",
        "plain",
        *_DW_TILES,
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
        ((n, k // 2), torch.uint8),
        ((m, k // 16), torch.float8_e4m3fn),
        ((n, k // 16), torch.float8_e4m3fn),
        ((m if mode == "row_restore" else 2,), torch.float32),
    ]
    if mode not in ("plain", "row_restore", *_DW_TILES):
        spec.append(((m,), torch.float32))
    if mode.startswith("adjoint"):
        spec.extend(
            [
                ((m, 2 * n), torch.bfloat16),
                ((128,), torch.float32),
                ((128,), torch.float32),
            ]
        )
    _check_buffers(a.device, [a, b, sa, sb, factors, *aux], spec)
    if any(t.data_ptr() % 16 for t in (a, b, sa, sb)):
        raise ValueError("Expected 16-byte aligned SiTU GEMM operands")
    out = _product_fake(a, b, sa, sb, factors, aux, mode, warps)
    with torch.cuda.device(a.device):
        operands = (_packed_fp4_view(a), _packed_fp4_view(b), sa, sb)
        if mode == "adjoint_strips":
            from .kernels.mxfp8_saved import launch
            from .kernels.situ_eden_adjoint import Derivative, compile_hidden

            dz = a.new_empty((m, n), dtype=torch.float32)
            compile_hidden(m, n, k)(
                *operands[:2],
                sa.view(m // 128, k // 128, 1024),
                sb.view(n // 128, k // 128, 1024),
                dz,
                factors,
            )
            for side in ("x", "w"):
                launch(Derivative(side, 4), m, n, dz, *aux, *out)
        elif mode in ("plain", "row_restore", *_DW_TILES):
            from .configs.pingpong import pingpong_config

            operands = (
                *operands[:2],
                sa.view(m // 128, k // 128, 1024),
                sb.view(n // 128, k // 128, 1024),
            )
            cfg = pingpong_config(
                fp4=True, tile_k=256 if k % 256 == 0 and not k128 else 128
            )
            if mode in _DW_TILES:
                from .kernels.situ_eden_adjoint import compile_small_dw

                fn = compile_small_dw(m, n, k, _DW_TILES[mode])
            elif mode == "row_restore":
                from .kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm

                # The existing row epilogue supports an ordinary dense matrix.
                fn = compile_nvfp4_grouped_gemm(
                    NVFP4Problem(m, n, k),
                    cfg,
                    experts=1,
                    outer_factor_mode="expert_row",
                )
            else:
                fn = compile_nvfp4_gemm(
                    NVFP4Problem(m, n, k), cfg, outer_factor_mode="pair"
                )
            fn(*operands, out[0], factors)
        else:
            if mode in _NATIVE_GATES:
                operands = (
                    *operands[:2],
                    sa.view(m // 128, k // 128, 1024),
                    sb.view(n // 128, k // 128, 1024),
                )
            if mode == "gate_pingpong_row":
                from .kernels.situ_eden_gate import compile_gate

                fn = compile_gate(m, n, k)
            else:
                fn = compile_fused(m, n, k, mode, warps)
            dest = out[0].view(-1) if mode.startswith("adjoint") else out[0]
            extra = tuple(
                t.view(torch.uint8).view(-1) if t.element_size() == 1 else t.view(-1)
                for t in out[1:]
            )
            fn(*operands, dest, (factors, *aux, *extra))
    return out


@_product.register_fake
def _product_fake(a, b, sa, sb, factors, aux, mode, warps, k128=False):
    m, n = a.shape[0], b.shape[0]
    if mode.startswith("adjoint"):
        out = [*_alloc(a, m, n * 2, True), *_alloc(a, n * 2, m, True)]
        if mode.endswith("_max"):
            out.extend(
                a.new_empty(m * n // 16384 * warps, dtype=torch.float32)
                for _ in range(2)
            )
        return out
    out = a.new_empty((m, n), dtype=torch.bfloat16)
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
    x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, alpha: float, compiled: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import Peaks

    _check_sm12x(x.device)
    m, k = x.shape
    o, h = down.shape
    _aligned(m, k)
    _aligned(2 * h, k)
    _aligned(o, h)
    _check_buffers(
        x.device,
        [x, gu, down],
        [
            ((m, k), torch.bfloat16),
            ((2 * h, k), torch.bfloat16),
            ((o, h), torch.bfloat16),
        ],
    )
    if alpha not in (0.0, 0.5, 1.0):
        raise ValueError("Unsupported SiTU peak equalization")
    aligned = all(t.data_ptr() % 16 == 0 for t in (x, gu, down))
    r, ones, factors = _peaks_fake(x, gu, down, alpha, compiled)
    partial = r.new_empty(m + 2 * h + o)
    launch(
        Peaks(k, h, o, alpha, compiled, aligned),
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
def _peaks_fake(x, gu, down, alpha, compiled):
    return (
        x.new_empty(x.shape[0], dtype=torch.float32),
        x.new_empty(gu.shape[0] + down.shape[0], dtype=torch.float32),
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
) -> list[torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare

    _check_sm12x(q.device)
    m, k = q.shape[0], q.shape[1] * 2
    _aligned(m, k, tmp.shape[0])
    if mode not in _PARTNERS or tmp.ndim != 2 or tmp.shape[1] != m // 16:
        raise ValueError("Mismatched contraction for SiTU operands")
    scalar = ((1,), torch.float32)
    _check_buffers(
        q.device,
        [q, s, f, signs, tmp, maximum, uniforms],
        [
            ((m, k // 2), torch.uint8),
            ((m, k // 16), torch.float8_e4m3fn),
            scalar,
            ((128,), torch.float32),
            (tmp.shape, torch.bfloat16),
            scalar,
            (tmp.shape, torch.float32),
        ],
    )
    if (cols, vpl) not in _TILES.values() or q.data_ptr() % 4:
        raise ValueError("Expected aligned packed operand")
    out = _join_fake(q, s, f, signs, tmp, maximum, uniforms, mode, cols)
    launch(
        prepare(
            mode,
            *tmp.shape,
            cols,
            vpl=vpl,
            pack_scales=pack_scales
            and tmp.data_ptr() % 8 == 0
            and uniforms.data_ptr() % 16 == 0,
        ),
        m,
        k,
        q,
        s,
        f,
        signs,
        *out[:2],
        tmp,
        maximum,
        uniforms,
        *out[2:],
    )
    return out


@_join.register_fake
def _join_fake(
    q, s, f, signs, tmp, maximum, uniforms, mode, cols, vpl=4, pack_scales=False
):
    return [
        *_alloc(q, q.shape[1] * 2, q.shape[0]),
        s.new_empty(tmp.shape),
        f.new_empty((2,)),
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
):
    cols, vpl = _geometry(tile, plan.transpose_cols)
    k128 = plan.dw_k128 if mode == "plain" else mode == "row_restore" and plan.dx_k128
    q, tmp, *partial = grad
    if plan.joint_round:
        uniforms = (
            torch.rand(tmp.shape, device=tmp.device, dtype=torch.float32)
            if draws is None
            else draws.view_as(tmp)
        )
        b, sb, sa, factors = _join(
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
        )
        if mode == "row_restore":
            factors = (factors[0] * factors[1]) / aux[0]
            aux = ()
        return _product(
            q, b, sa, sb, factors, list(aux), mode, plan.adjoint_warps, k128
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


def _mm(a, b, warps, mode="plain", *aux, k128=False, factors=None):
    if mode == "row_restore":
        factors = (a[2] * b[2]) / aux[0]
        aux = ()
    elif factors is None:
        factors = torch.cat((a[2], b[2]))
    return _product(a[0], b[0], a[1], b[1], factors, list(aux), mode, warps, k128)


class _SiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, alpha, plan, square, history):
        suffix = "" if square else "_row"
        prefix = "linear_" if plan.linear_pack else ""
        factors = None
        if history is None and plan.joint_peaks and alpha in (0, 0.5, 1):
            r, ones, factors = _peaks(
                x, gu, down, float(alpha), torch.compiler.is_compiling()
            )
            rg, rd = ones.split((gu.shape[0], down.shape[0]))
        else:
            r = _equalizer(x, alpha)
            rg, rd = r.new_ones(gu.shape[0]), r.new_ones(down.shape[0])
        ctx.joint_peaks = factors is not None
        native_gate = plan.gate_path != "standard"
        x_mode = prefix + "input" + suffix
        if native_gate:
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
        if factors is not None:
            fx, fg, fz, fd = factors.split(1)
            a, b, w = (
                (*_prepare(src, [f, eq], mode), f)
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
        gate = "gate_stripe" if plan.gate_stripe else "gate"
        if native_gate:
            gate = "gate_" + plan.gate_path
        elif plan.gate_staged:
            gate = "gate_staged"
        pre, q, s = _mm(
            a,
            b,
            plan.gate_warps,
            gate + suffix,
            r,
            factors=factors[:2] if factors is not None else None,
        )
        z = (q, s, fz if factors is not None else r.new_full((1,), 1 / 16))
        ctx.save_for_backward(r, pre, *a, *b, *w, *z)
        ctx.plan = plan
        out = _mm(
            z,
            w,
            plan.gate_warps,
            k128=plan.down_k128,
            factors=factors[2:] if factors is not None else None,
        )[0]
        if history is None:
            return out
        return out, next_peak

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, *unused):
        r, pre, *packed = ctx.saved_tensors
        a, b, w, z = packed[:3], packed[3:6], packed[6:9], packed[9:]
        nx, ng, nd = ctx.needs_input_grad[:3]

        dy = dy.contiguous()
        dx = dg = dd = None
        batch = ctx.plan.batch_draws and nx and ng and nd
        rw = rx = rgx = rgw = None
        if batch:
            n = dy.numel() // 16
            p = pre.numel() // 16
            draw = torch.rand(512 + 2 * (n + p), device=dy.device, dtype=torch.float32)
            coin, rw, rx, rgx, rgw = draw.split((512, n, n, p, p))
            sw, sx, sgx, sgw = coin.view(4, 128).unbind(0)
        if nd:
            if not batch:
                sw = _signs(dy)
            dd = _backward_mm(
                _prepare(
                    dy, [sw], "dw", *_geometry(ctx.plan.dy_tile, ctx.plan.dy_cols)
                ),
                z,
                sw,
                "partner_z",
                rw,
                ctx.plan,
                ctx.plan.z_tile,
                ctx.plan.down_dw_tile or "plain",
            )[0]
        if nx or ng:
            if not batch:
                sx, sgx, sgw = _signs(dy), _signs(dy), _signs(dy)
            path = ctx.plan.adjoint_path
            mode = ("adjoint_keep" if ctx.plan.keep_derivative else "adjoint") + (
                "_xor" if ctx.plan.xor_exchange else ""
            )
            if path == "strips":
                mode = "adjoint_strips"
            elif path == "wide_refine":
                mode += "_v16_bank_refine"
            elif path == "wide_bank":
                mode += "_v16_bank"
            elif path in ("wide", "wide_max"):
                mode += "_v16_max" if path == "wide_max" else "_v16"
            qx, tx, qw, tw, *peaks = _backward_mm(
                _prepare(dy, [sx], "dx"),
                w,
                sx,
                "partner_z" if path == "strips" else "partner_down",
                rx,
                ctx.plan,
                ctx.plan.down_tile,
                mode,
                r,
                pre,
                sgx,
                sgw,
            )
            mx = mw = None
            if nx and ng and ctx.plan.joint_round and ctx.joint_peaks and not peaks:
                mx, mw = _gradient_peaks(tx, tw).split(1)
            if nx:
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
                    maximum=mx,
                )[0]
            if ng:
                dg = _backward_mm(
                    (qw, tw, *peaks[1:]),
                    a,
                    sgw,
                    "partner_z" if ctx.plan.gate_path != "standard" else "partner_dw",
                    rgw,
                    ctx.plan,
                    ctx.plan.x_tile,
                    ctx.plan.gu_dw_tile or "plain",
                    maximum=mw,
                )[0]
        return dx, dg, dd, None, None, None, None


def situ_eden(
    x, gate_up_weight, down_weight, *, alpha=0.5, warps=16, square=False, schedule=None
):
    """Experimental SiTU with paired 128-wide rotations and BF16 boundaries.

    Square shares the forward scale across 16 rows. False selects 1x16.
    Alpha controls detached row equalization. Warps selects the number of
    SM120 MMA warps. M, K, H and O must be positive multiples of 128.
    """
    flat, schedule = _arguments(
        x, gate_up_weight, down_weight, alpha, warps, square, schedule
    )
    out = _SiTU.apply(flat, gate_up_weight, down_weight, alpha, schedule, square, None)
    return out.view(*x.shape[:-1], down_weight.shape[0])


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
