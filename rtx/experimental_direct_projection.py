"""Opt-in fixed 4/6 training projections with direct BF16-source gradients."""

import torch

from .configs.projection_pipeline import PREFIX
from .experimental_eden_projection import _pack_pair
from .experimental_situ_eden import (
    _SPLIT_DW,
    _aligned,
    _alloc,
    _check_buffers,
    _check_split_dw,
    _dual_peaks_fake,
    _product,
)


@torch.library.custom_op(
    "rtx_experimental::direct_pack", mutates_args=(), device_types="cuda"
)
def _direct_pack(x: torch.Tensor, w: torch.Tensor) -> list[torch.Tensor]:
    from .fp4 import _check_sm12x
    from .kernels.eden_direct import SaveBoth
    from .kernels.mxfp8_saved import launch

    _check_sm12x(x.device)
    m, d = x.shape
    n = w.shape[0]
    _aligned(m, n, d)
    _check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
    )
    out = _pack_fake(x, w)
    x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (x, w))
    launch(SaveBoth(), m, d, x, w, *out)
    return out


@_direct_pack.register_fake
def _pack_fake(x, w):
    return [
        *_alloc(x, *x.shape),
        *_alloc(w, *w.shape),
        *_alloc(x, *x.T.shape),
        *_alloc(w, *w.T.shape),
        x.new_empty(2, dtype=torch.float32),
    ]


@torch.library.custom_op(
    "rtx_experimental::direct_axes", mutates_args=(), device_types="cuda"
)
def _direct_axes(
    y: torch.Tensor, u: torch.Tensor, sources: list[torch.Tensor]
) -> list[torch.Tensor]:
    return _axes_impl(y, u, sources)


def _axes_impl(y, u, sources, *, seeded=False, zero_safe=False):
    from .fp4 import _check_sm12x
    from .kernels.eden_direct import RoundAxes, RoundBoth
    from .kernels.eden_dual_gradient import DualGradient, GuardedDualGradient
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare

    _check_sm12x(y.device)
    m, n = y.shape
    _aligned(m, n)
    uniform_spec = ((2,), torch.int32) if seeded else ((m * n // 8,), torch.float32)
    _check_buffers(y.device, [y, u], [(y.shape, torch.bfloat16), uniform_spec])
    if sources:
        x, w = sources
        d = x.shape[1]
        _aligned(m, n, d)
        _check_buffers(
            y.device, sources, [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
        )
    dummy = y.new_empty(128, dtype=torch.float32) if seeded else u[:128]
    qx, tx, qw, tw, peaks = _dual_peaks_fake(y, dummy, dummy)
    partial = peaks.new_empty(2 * (m * n // 4096))
    launch(
        (GuardedDualGradient if zero_safe else DualGradient)(True, False),
        m,
        n,
        y if y.data_ptr() % 16 == 0 else y.clone(),
        dummy,
        dummy,
        qx,
        tx,
        qw,
        tw,
        partial,
        peaks,
    )
    _, ax, _, aw, fx, fw, *extra = _axes_fake(y, dummy, sources)
    left, right = (prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    if seeded:
        from .kernels.situ_e32 import Seeded

        # The original uniform tail followed two reserved 128-value vectors.
        rounding = RoundBoth(Seeded(left, 256), Seeded(right, 256 + tx.numel()))
        draws = (u, u)
    else:
        rounding = RoundBoth(left, right)
        draws = (u if u.data_ptr() % 16 == 0 else u.clone()).chunk(2)
    args = (tx, tw, *peaks.split(1), *draws, ax, aw, fx, fw)
    if sources:
        x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in sources)
        launch(RoundAxes(rounding), m, d, x, w, *extra, *args)
    else:
        launch(rounding, m, n, *args)
    return [qx, ax, qw, aw, fx, fw, *extra]


@_direct_axes.register_fake
def _axes_fake(y, u, sources):
    result = [
        *_alloc(y, *y.shape),
        *_alloc(y, *y.T.shape),
        u.new_empty(2),
        u.new_empty(2),
    ]
    for t in sources:
        result.extend(_alloc(t, *t.T.shape))
    return result


_COOPERATIVE = {"coop_3": 3, "coop_4": 4}


def _gemm(a, b, sa, sb, f, tile):
    if tile in _COOPERATIVE:
        return _cooperative_product(a, b, sa, sb, f, tile)
    if tile == "k256_full_n":
        return _full_n(a, b, sa, sb, f)
    return _product(
        a, b, sa, sb, f, [], "plain" if tile == "k256" else tile, 16, tile == "plain"
    )[0]


def _prepared(a, b, sa, sb, f, tile, out):
    from .configs.nvfp4 import NVFP4Problem
    from .configs.pingpong import pingpong_config
    from .experimental_situ_eden import _DW_TILES
    from .fp4 import _packed_fp4_view
    from .kernels.nvfp4_gemm import compile_nvfp4_gemm, compile_wide_projection
    from .kernels.situ_eden_adjoint import compile_small_dw

    m, n = out.shape
    k = a.shape[1] * 2
    _aligned(m, n, k)
    _check_buffers(
        out.device,
        [a, b, sa, sb, f],
        [
            ((m, k // 2), torch.uint8),
            ((n, k // 2), torch.uint8),
            ((m, k // 16), torch.float8_e4m3fn),
            ((n, k // 16), torch.float8_e4m3fn),
            ((2,), torch.float32),
        ],
    )
    if any(t.data_ptr() % 16 for t in (a, b, sa, sb)):
        raise ValueError("Expected aligned NVFP4 projection operands")
    if tile in _SPLIT_DW:
        from .kernels.mxfp8_saved import launch
        from .kernels.situ_split_dw import FinishDW, compile_dw

        shape, parts = _SPLIT_DW[tile]
        _check_split_dw(m, n, k, parts)
        split = compile_dw(m, n, k, shape, parts)
        operands = (
            _packed_fp4_view(a),
            _packed_fp4_view(b),
            sa.view(m // 128, k // 128, 1024),
            sb.view(n // 128, k // 128, 1024),
        )

        def reduce_dw():
            # Allocate and release partials on the actual dW stream.
            partial = f.new_empty((parts, m, n))
            split(*operands, partial.view(-1, n), f)
            launch(FinishDW(parts), m, n, partial, f, out)

        return reduce_dw
    if tile in _COOPERATIVE:
        from .kernels.nvfp4_gemm import compile_handoff_projection

        # Both products follow the operand pack on the caller stream. The
        # paired launch waits for that stream before dispatching the second.
        fn = compile_handoff_projection(
            NVFP4Problem(m, n, k),
            _COOPERATIVE[tile],
            out.device.index,
            wait_for_pack=False,
        )
    elif tile in _DW_TILES:
        fn = compile_small_dw(m, n, k, _DW_TILES[tile])
    else:
        if tile not in ("plain", "k256", "projection_wide", "k256_full_n") or (
            tile != "plain" and k % 256
        ):
            raise ValueError("Invalid paired projection tile")
        cfg = pingpong_config(
            fp4=True,
            tile_k=128 if tile == "plain" else 256,
            swizzle=n // 128 if tile == "k256_full_n" else 1,
        )
        prob = NVFP4Problem(m, n, k)
        fn = (
            compile_wide_projection(prob, cfg)
            if tile == "projection_wide"
            else compile_nvfp4_gemm(prob, cfg, outer_factor_mode="pair")
        )
    args = (
        _packed_fp4_view(a),
        _packed_fp4_view(b),
        sa.view(m // 128, k // 128, 1024),
        sb.view(n // 128, k // 128, 1024),
        out,
        f,
    )
    return lambda: fn(*args)


@torch.library.custom_op(
    "rtx_experimental::direct_full_n", mutates_args=(), device_types="cuda"
)
def _full_n(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    f: torch.Tensor,
) -> torch.Tensor:
    """Packed K256 forward with output-channel tiles varying fastest."""
    from .fp4 import _check_sm12x

    _check_sm12x(a.device)
    with torch.cuda.device(a.device):
        out = _full_n_fake(a, b, sa, sb, f)
        _prepared(a, b, sa, sb, f, "k256_full_n", out)()
        return out


@_full_n.register_fake
def _full_n_fake(a, b, sa, sb, f):
    return a.new_empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op(
    "rtx_experimental::direct_cooperative", mutates_args=(), device_types="cuda"
)
def _cooperative_product(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    f: torch.Tensor,
    tile: str,
) -> torch.Tensor:
    """Consume the existing packed pair without triggering dependent launch."""
    if tile not in _COOPERATIVE:
        raise ValueError("Expected a cooperative schedule")
    with torch.cuda.device(a.device):
        out = _full_n_fake(a, b, sa, sb, f)
        _prepared(a, b, sa, sb, f, tile, out)()
        return out


@_cooperative_product.register_fake
def _cooperative_fake(a, b, sa, sb, f, tile):
    return _full_n_fake(a, b, sa, sb, f)


@torch.library.custom_op(
    "rtx_experimental::direct_products", mutates_args=(), device_types="cuda"
)
def _direct_products(
    x: list[torch.Tensor],
    w: list[torch.Tensor],
    dx_tile: str,
    dw_tile: str,
    dx_first: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fork after all operands are ready. Both outputs belong to the caller stream."""
    from .experimental_ms_eden import _launch_paired
    from .fp4 import _check_sm12x

    if len(x) != 5 or len(w) != 5 or w[0].device != x[0].device:
        raise ValueError("Two packed projection products required")
    device = x[0].device
    _check_sm12x(device)
    with torch.cuda.device(device):
        dx, dw = _products_fake(x, w, dx_tile, dw_tile, dx_first)
        run_x = _prepared(*x, dx_tile, dx)
        run_w = _prepared(*w, dw_tile, dw)
        _launch_paired(run_x, run_w, (*w, dw), device, caller_first=dx_first)
    return dx, dw


@_direct_products.register_fake
def _products_fake(x, w, dx_tile, dw_tile, dx_first):
    return tuple(
        p[0].new_empty((p[0].shape[0], p[1].shape[0]), dtype=torch.bfloat16)
        for p in (x, w)
    )


def _split_rows(m, d, n):
    if (m, d) == (65536, 768):
        return {768: 32768, 2304: 16384}.get(n)
    return None


@torch.library.custom_op(
    "rtx_experimental::direct_split_projection", mutates_args=(), device_types="cuda"
)
def _split_projection(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Reuse one packed input slab and one weight pack within this forward."""
    from .fp4 import _check_sm12x
    from .kernels.eden_projection import PairPack
    from .kernels.mxfp8_saved import launch

    _check_sm12x(x.device)
    m, d = x.shape
    n = w.shape[0]
    rows = _split_rows(m, d, n)
    if rows is None:
        raise ValueError("Unsupported split projection shape")
    _check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
    )
    with torch.cuda.device(x.device):
        x, w = (v if v.data_ptr() % 16 == 0 else v.clone() for v in (x, w))
        out = _split_fake(x, w)
        qx, ax = _alloc(x, rows, d)
        qw, aw = _alloc(w, n, d)
        f = x.new_empty(2, dtype=torch.float32)
        pack = PairPack(d, True)
        for start in range(0, m, rows):
            # A zero W grid leaves the first pack intact. GEMMs on this
            # stream consume each X slab before the next pack overwrites it.
            part = x.narrow(0, start, rows)
            launch(pack, rows, n if start == 0 else 0, part, w, f, qx, ax, qw, aw)
            _prepared(qx, qw, ax, aw, f, "k256_full_n", out.narrow(0, start, rows))()
        return out


@_split_projection.register_fake
def _split_fake(x, w):
    return x.new_empty((x.shape[0], w.shape[0]))


_HANDOFF = {"handoff_3": 3, "handoff_4": 4}


def _handoff_eligible(m, d, n, sms):
    return d == 512 and m * n <= sms * 128 * 128


@torch.library.custom_op(
    "rtx_experimental::direct_handoff", mutates_args=(), device_types="cuda"
)
def _handoff_projection(x: torch.Tensor, w: torch.Tensor, stages: int) -> torch.Tensor:
    """Keep the producer and its dependent GEMM adjacent on one stream."""
    from .configs.nvfp4 import NVFP4Problem
    from .experimental_eden_projection import _pack_pair_fake
    from .fp4 import _check_sm12x, _packed_fp4_view
    from .kernels.eden_projection import HandoffPack
    from .kernels.mxfp8_saved import launch
    from .kernels.nvfp4_gemm import compile_handoff_projection

    _check_sm12x(x.device)
    m, d = x.shape
    n = w.shape[0]
    _aligned(m, n, d)
    _check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
    )
    info = torch.cuda.get_device_properties(x.device)
    if (
        (info.major, info.minor) != (12, 0)
        or not _handoff_eligible(m, d, n, info.multi_processor_count)
        or stages not in (3, 4)
    ):
        raise ValueError("Expected one SM120 wave with K512 and three or four stages")
    with torch.cuda.device(x.device):
        fn = compile_handoff_projection(NVFP4Problem(m, n, d), stages, x.device.index)
        x, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, w))
        qx, sx, qw, sw, f = _pack_pair_fake(
            x, w, x.new_empty(0, dtype=torch.float32), True
        )
        y = x.new_empty(m, n)
        args = (
            _packed_fp4_view(qx),
            _packed_fp4_view(qw),
            sx.view(m // 128, 4, 1024),
            sw.view(n // 128, 4, 1024),
            y,
            f,
        )
        launch(HandoffPack(d, True), m, n, x, w, f, qx, sx, qw, sw)
        fn(*args)
        return y


@_handoff_projection.register_fake
def _handoff_fake(x, w, stages):
    return x.new_empty((x.shape[0], w.shape[0]))


@torch.library.custom_op(
    "rtx_experimental::projection_pipeline", mutates_args=(), device_types="cuda"
)
def _pipeline(x: torch.Tensor, w: torch.Tensor, key: str) -> torch.Tensor:
    from .configs.nvfp4 import NVFP4Problem
    from .configs.projection_pipeline import Pipeline
    from .experimental_eden_projection import _pack_pair_fake
    from .kernels.projection_pipeline import run

    plan = Pipeline.parse(key)
    m, d = x.shape
    n = w.shape[0]
    _aligned(m, n, d)
    _check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
    )
    info = torch.cuda.get_device_properties(x.device)
    if (info.major, info.minor, d) != (12, 0, 512) or not plan.legal(
        m, n, info.multi_processor_count
    ):
        raise ValueError("Unsupported SM120 projection pipeline")
    with torch.cuda.device(x.device):
        x, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, w))
        packed = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
        return run(NVFP4Problem(m, n, d), plan, x, w, *packed)


@_pipeline.register_fake
def _pipeline_fake(x, w, key):
    return x.new_empty((x.shape[0], w.shape[0]))


def _direct_forward(x, w, tile):
    if tile.startswith(PREFIX):
        return _pipeline(x, w, tile)
    if tile in _HANDOFF:
        return _handoff_projection(x, w, _HANDOFF[tile])
    if tile == "k256_split":
        return _split_projection(x, w)
    qx, ax, qw, aw, f = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
    return _gemm(qx, qw, ax, aw, f, tile)


class _Direct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, prepack, fwd, dx, dw, parallel):
        ctx.parallel = parallel
        ctx.dx, ctx.dw, ctx.prepack = dx, dw, prepack
        if prepack:
            qx, ax, qw, aw, *saved, f = _direct_pack(x, w)
            ctx.save_for_backward(*saved)
            return _gemm(qx, qw, ax, aw, f, fwd)
        ctx.save_for_backward(x, w)
        return _direct_forward(x, w, fwd)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, y):
        # Reserve the original two RHT sign vectors in the RNG stream.
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        saved = ctx.saved_tensors
        qx, ax, qw, aw, fx, fw, *extra = _direct_axes(
            y.contiguous(), draws[256:], [] if ctx.prepack else list(saved)
        )
        xt, xa, wt, wa = saved if ctx.prepack else extra
        if ctx.parallel != "serial" and all(ctx.needs_input_grad[:2]):
            dx, dw = _direct_products(
                [qx, wt, ax, wa, fx],
                [qw, xt, aw, xa, fw],
                ctx.dx,
                ctx.dw,
                ctx.parallel == "dx_first",
            )
        else:
            dx = _gemm(qx, wt, ax, wa, fx, ctx.dx) if ctx.needs_input_grad[0] else None
            dw = _gemm(qw, xt, aw, xa, fw, ctx.dw) if ctx.needs_input_grad[1] else None
        return dx, dw, None, None, None, None, None


def direct_projection(
    x, weight, *, prepack=False, fwd="plain", dx="plain", dw="64x128", parallel="serial"
):
    """Aligned experimental NVFP4 training with BF16 X and W and fixed outer scales.

    Both operands use independent 4/6 fits on each axis, with outer factors
    of 2^-7 (X) and 2^-10 (W). Large outliers can clip. Gradient scales use
    stochastic MS-EDEN without rotation. Prepacking retains two FP4 column
    layouts. Otherwise backward reads the saved BF16 originals and packs
    columns during scale rounding. Plain uses K128, wide stores require K256.
    k256_full_n visits all output tiles for each input tile before advancing.
    k256_split interleaves packing and GEMMs on 64K D768 projection rows.
    The handoff_3 and handoff_4 schedules overlap GEMM setup with fixed
    row packing for one SM120 wave at K512. Both retain BF16 for backward.
    coop_3 and coop_4 use the same one-wave GEMM on existing packed
    operands after prepacking or preparing the input gradient.
    Parallel schedules fork the independent gradient GEMMs after packing.
    Explicit split-K dW tiles use four bytes of scratch per weight per
    partition and change the FP32 addition order before BF16 rounding.
    """
    if (
        x.ndim < 2
        or weight.ndim != 2
        or x.shape[-1] != weight.shape[1]
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or x.device != weight.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or min(*x.shape, *weight.shape) < 1
    ):
        raise ValueError("Expected contiguous BF16 input and compatible weight")
    a = x.view(-1, x.shape[-1])
    m, d = a.shape
    n = weight.shape[0]
    _aligned(m, n, d)
    if type(prepack) is not bool or dw not in (
        "64x64",
        "64x128",
        "plain",
        "k256",
        *_SPLIT_DW,
    ):
        raise ValueError("Invalid direct projection schedule")
    if dw in _SPLIT_DW:
        _check_split_dw(n, d, m, _SPLIT_DW[dw][1])
    if fwd == "k256_full_n" and (d % 256 or n < 256):
        raise ValueError("Full N requires K256 and at least two output tiles")
    if fwd == "k256_split" and (prepack or _split_rows(m, d, n) is None):
        raise ValueError("Split projection requires a supported shape and BF16 saves")
    pipeline = isinstance(fwd, str) and fwd.startswith(PREFIX)
    if (pipeline or fwd in _HANDOFF) and (prepack or d != 512):
        raise ValueError("Projection handoff requires K512 and BF16 saves")
    if fwd in _COOPERATIVE and (not prepack or d != 512):
        raise ValueError("Cooperative forward requires prepacking and K512")
    if dx in _COOPERATIVE and n != 512:
        raise ValueError("Cooperative dX requires K512")
    tiles = ("plain", "projection_wide", "k256")
    if (
        (
            not pipeline
            and fwd
            not in (*tiles, "k256_full_n", "k256_split", *_HANDOFF, *_COOPERATIVE)
        )
        or dx not in (*tiles, *_COOPERATIVE)
        or (fwd != "plain" and d % 256)
        or (dx != "plain" and n % 256)
    ):
        raise ValueError("Expected plain or a compatible K256 schedule")
    if dw == "k256" and m % 256:
        raise ValueError("Expected K256 alignment")
    if parallel not in ("serial", "dx_first", "dw_first"):
        raise ValueError("Invalid projection stream order")
    return _Direct.apply(a, weight, prepack, fwd, dx, dw, parallel).view(
        *x.shape[:-1], n
    )
