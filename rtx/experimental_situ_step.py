"""One-window weight reuse for H128 SiTU expert training on SM120."""

from contextlib import contextmanager
from dataclasses import replace
from itertools import pairwise

import torch

from ._frozen_situ import _run, _validate_weights
from ._moe_saved import product_rejection
from .experimental_situ_eden import _peaks
from .experimental_situ_moe import SiTUExpertSchedule, _routed, _square_weights
from .moe import MXFP8MoEConfig, _config_key, _validate


def _schedule(gu, down, schedule):
    _validate_weights(gu, down)
    e, d, h = down.shape
    if isinstance(schedule, SiTUExpertSchedule):
        # Reuse cannot change the dX panel layout with the next token count.
        if schedule.dx_panel is None:
            schedule = replace(schedule, dx_panel=0)
        for panel in (schedule.dx_panel, schedule.down_panel):
            if (
                type(panel) is not int
                or panel < 0
                or panel % 128
                or (panel and d % panel)
            ):
                raise ValueError("Invalid packed expert panel")
        if not schedule.pack_scales or schedule.adjoint not in (
            "paired",
            "paired_wide",
            "strips",
            "strips_wide",
            "wide_route",
            "wide_refine",
        ):
            raise ValueError("Expected square H128 hidden-route SiTU schedule")
        schedule.plan(rotation_size=16, square_weights=True)
    elif isinstance(schedule, MXFP8MoEConfig):
        if (
            schedule.gate_up_state != "bf16"
            or not schedule.save_expert_output
            or schedule.prepared.input_preparation != "quantize_once"
            or product_rejection(schedule, (128, d, e, 128, 1, h))
        ):
            raise ValueError(
                "Expected MXFP8 SiTU with saved BF16 gate/up and expert output"
            )
    else:
        raise TypeError("Expected SiTUExpertSchedule or MXFP8MoEConfig")
    return schedule


def _check_masters(gu, down, g, w):
    _validate_weights(gu, down)
    spans = []
    for param, master in ((gu, g), (down, w)):
        if (
            master.device != param.device
            or master.dtype != torch.float32
            or master.shape != param.shape
            or not master.is_contiguous()
        ):
            raise ValueError("Expected matching contiguous FP32 master weights")
        for t in (param, master):
            start = t.data_ptr()
            spans.append((start, start + t.nbytes))
    spans.sort()
    if any(a[1] > b[0] for a, b in pairwise(spans)):
        raise ValueError("Expected disjoint weight buffers")


@torch.library.custom_op(
    "rtx_experimental::situ_cast_weights_",
    mutates_args=("gu", "down"),
    device_types="cuda",
)
def _cast_weights_(
    gu: torch.Tensor,
    down: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    peaks: bool,
    rounds: int,
) -> torch.Tensor:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_weight_cast import WeightCast

    _check_masters(gu, down, g, w)
    if rounds not in (1, 2, 4, 8, 16):
        raise ValueError("Unsupported cast rounds")
    if any(
        t.data_ptr() % align for t, align in ((gu, 16), (down, 16), (g, 32), (w, 32))
    ):
        # Offset views retain ordinary copy and peak-scan semantics.
        gu.copy_(g)
        down.copy_(w)
        if peaks:
            return _weight_factors(gu, down)
        return g.new_empty(0)
    n = w.numel() // (rounds * 256)
    out = _cast_weights_fake(gu, down, g, w, peaks, rounds)
    launch(
        WeightCast(rounds, peaks),
        n,
        0,
        g,
        w,
        gu,
        down,
        g.new_empty(3 * n if peaks else 0),
        out,
    )
    return out


@_cast_weights_.register_fake
def _cast_weights_fake(gu, down, g, w, peaks, rounds):
    return g.new_empty(2 if peaks else 0)


@torch.library.custom_op(
    "rtx_experimental::situ_update_factors", mutates_args=(), device_types="cuda"
)
def _update_factors(partial: torch.Tensor) -> torch.Tensor:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_weight_cast import UpdateFactors

    out = _update_factors_fake(partial)
    if partial.data_ptr() % 16:
        raise ValueError("Expected 16-byte aligned update partials")
    launch(UpdateFactors(), partial.numel() // 3, 0, partial, out)
    return out


@_update_factors.register_fake
def _update_factors_fake(partial):
    if (
        partial.dtype != torch.float32
        or partial.ndim != 1
        or not partial.is_contiguous()
        or not partial.numel()
        or partial.numel() % 12
    ):
        raise ValueError("Expected contiguous FP32 update partials for 2:1 weights")
    return partial.new_empty(2)


@torch.library.custom_op(
    "rtx_experimental::situ_published_peaks", mutates_args=(), device_types="cuda"
)
def _published_peaks(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    experts: int,
    compiled: bool,
    peak_warps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import Peaks

    r, factors = _published_peaks_fake(x, g, w, experts, compiled, peak_warps)
    if any(t.data_ptr() % 16 for t in (x, g, w)):
        raise ValueError("Expected 16-byte aligned input and peak banks")
    m, d = x.shape
    if peak_warps:
        from .kernels.situ_published import PackedPeaks, PublishedReduction

        peaks = PackedPeaks(
            d, 128, experts * d, 0.5, compiled, True, experts, published=True
        )
        factors.zero_()
        launch(
            PublishedReduction(peaks, "joint", peak_warps),
            m + peaks.weight_chunks,
            d,
            x,
            g,
            w,
            r,
            factors,
        )
        return r, factors
    op = Peaks(d, 128, experts * d, 0.5, compiled, True, experts, published=True)
    partial = r.new_empty(m + op.weight_chunks)
    launch(op, m, d, x, g, w, r, r.new_empty(0), partial, factors)
    return r, factors


@_published_peaks.register_fake
def _published_peaks_fake(x, g, w, experts, compiled, peak_warps=0):
    from .experimental_situ_eden import _aligned, _check_buffers

    m, d = x.shape
    _aligned(m, d)
    if (
        type(peak_warps) is not int
        or peak_warps not in (0, 4, 16)
        or (peak_warps and (experts != 32 or d != 512 or m not in (4096, 8192)))
    ):
        raise ValueError(
            "Direct peak reduction requires 4 or 16 warps on E32 D512 at 4K or 8K"
        )
    if experts < 2 or (experts * d) % 1024:
        raise ValueError("Expected complete H128 peak blocks")
    _check_buffers(
        x.device,
        [x, g, w],
        [
            ((m, d), torch.bfloat16),
            ((2 * experts * d,), torch.bfloat16),
            ((experts * d,), torch.bfloat16),
        ],
    )
    return x.new_empty(m, dtype=torch.float32), x.new_empty(4, dtype=torch.float32)


@torch.library.custom_op(
    "rtx_experimental::situ_published_grid", mutates_args=(), device_types="cuda"
)
def _published_grid(
    x: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    r: torch.Tensor,
    factors: torch.Tensor,
    inverse: torch.Tensor,
    dx_panel: int,
    down_panel: int,
    reverse: bool,
    shared_input: bool = False,
    early_quarters: int = 4,
    concurrent_gate: str = "",
) -> list[torch.Tensor]:
    from .experimental_situ_eden import _check_buffers
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_grouped_scatter import WarpScatter
    from .kernels.situ_published import PublishedGrid
    from .kernels.situ_square_weights import StreamingSquareWeights

    _check_publish_split(early_quarters, concurrent_gate, shared_input)
    _validate_weights(gu, down)
    e, d, h = down.shape
    n, k = inverse.shape
    if (
        h != 128
        or d % 256
        or n < 1
        or n % 128
        or not 1 <= k <= min(8, e)
        or n * k % (128 * e)
        or n * k * d >= 2**31
    ):
        raise ValueError("Expected full balanced H128 slots")
    for width in (dx_panel, down_panel):
        if width and (width < 128 or width % 128 or d % width):
            raise ValueError("Invalid published expert panel")
    _check_buffers(
        gu.device,
        [x, r, factors, inverse],
        [
            ((n, d), torch.bfloat16),
            ((n,), torch.float32),
            ((4,), torch.float32),
            ((n, k), torch.int64),
        ],
    )
    x, gu, down = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, gu, down))
    out = _published_grid_fake(
        x, gu, down, r, factors, inverse, dx_panel, down_panel, reverse, shared_input
    )
    kernel = PublishedGrid(
        StreamingSquareWeights(256, d, True, True, dx_panel),
        StreamingSquareWeights(d, 128, False, True, down_panel),
        WarpScatter(d, k),
        e * d // 32,
        reverse,
        early_quarters,
    )
    launch(
        kernel,
        n,
        d,
        x,
        gu,
        down,
        r,
        factors,
        factors[1:2],
        *out[:4],
        factors[3:],
        *out[4:8],
        inverse,
        *out[8:],
    )
    if concurrent_gate:
        from .experimental_ms_eden import _launch_paired
        from .experimental_situ_eden import _product
        from .kernels.situ_published import PublishedTail

        # Pack the remaining down tiles on a side stream. Only the following
        # down projection reads those tiles. Gate/up consumes the completed prefix.
        inputs = (down, factors[3:], *out[4:8])

        def pack():
            launch(
                PublishedTail(kernel.down, kernel.down_blocks, kernel.early, reverse),
                e * d,
                h,
                *inputs,
            )

        def gate():
            out.extend(
                _product(
                    out[8],
                    out[0],
                    out[9],
                    out[1],
                    factors[:2],
                    [out[10]],
                    "gate_" + concurrent_gate + "_row",
                    16,
                    experts=e,
                )
            )

        _launch_paired(gate, pack, inputs, gu.device, caller_first=True)
    return out


@_published_grid.register_fake
def _published_grid_fake(
    x,
    gu,
    down,
    r,
    factors,
    inverse,
    dx_panel,
    down_panel,
    reverse,
    shared_input=False,
    early_quarters=4,
    concurrent_gate="",
):
    from .experimental_situ_eden import _alloc
    from .experimental_situ_moe import _scatter_fake, _square_weights_fake

    _check_publish_split(early_quarters, concurrent_gate, shared_input)
    e = gu.shape[0]
    out = [
        *_square_weights_fake(gu.flatten(0, 1), factors, e, True, True, dx_panel),
        *_square_weights_fake(down.flatten(0, 1), factors, e, False, True, down_panel),
        *_scatter_fake(x, factors, r, inverse),
        *(_alloc(x, *x.shape) if shared_input else ()),
    ]
    if concurrent_gate:
        from .experimental_situ_eden import _product_fake

        out.extend(
            _product_fake(
                out[8],
                out[0],
                out[9],
                out[1],
                factors[:2],
                [out[10]],
                "gate_" + concurrent_gate + "_row",
                16,
                experts=e,
            )
        )
    return out


def _check_publish_split(early_quarters, gate, shared_input):
    if type(early_quarters) is not int or not 0 <= early_quarters <= 4:
        raise ValueError("Expected early_quarters between 0 and 4")
    if early_quarters == 4:
        if gate:
            raise ValueError("Serial packing does not launch gate/up")
    elif gate not in ("tma", "pingpong", "register", "fma"):
        raise ValueError("Expected a native routed gate")
    if type(shared_input) is not bool:
        raise ValueError("Expected boolean shared input")


def published_situ_experts(
    x,
    gu,
    down,
    route,
    peaks,
    *,
    schedule,
    reverse=True,
    graph_cast=False,
    early_quarters=4,
    peak_warps=0,
):
    """Use freshly published BF16 warp maxima for balanced H128 training.

    Supply one flat BF16 absmax per 128 contiguous elements of each current
    model bank, in (gate_up, down) order. Refresh both summaries on every
    weight change, including checkpoint restore. The caller owns freshness.
    The two bank factors and input equalizers are recomputed on every call.
    This experimental path always uses streaming reads and joint scatter.
    early_quarters selects how many quarters of the down bank to pack before
    gate/up. The remainder runs concurrently. Four preserves serial execution.
    peak_warps=4 or 16 enables direct CTA maximum updates on E32 D512
    at 4K or 8K. Zero retains the two-stage reduction.
    graph_cast exposes the existing BF16 gradient rounding to Inductor when
    a downstream BF16 boundary already supplies a rounded gradient.
    """
    _validate_published(x, gu, down, route, peaks, schedule, reverse, graph_cast)
    _check_publish_split(
        early_quarters, schedule.gate if early_quarters != 4 else "", False
    )
    e = gu.shape[0]
    with torch.no_grad():
        r, f = _published_peaks(x, *peaks, e, torch.compiler.is_compiling(), peak_warps)
        packed = _published_grid(
            x,
            gu,
            down,
            r,
            f,
            route[2],
            schedule.dx_panel,
            schedule.down_panel,
            reverse,
            False,
            early_quarters,
            schedule.gate if early_quarters < 4 else "",
        )
    return _apply(x, gu, down, route, schedule, (r, f, *packed), graph_cast=graph_cast)


def _validate_published(x, gu, down, route, peaks, schedule, reverse, graph_cast):
    if type(graph_cast) is not bool:
        raise ValueError("Expected bool graph_cast")
    if len(route) != 3 or len(peaks) != 2 or type(reverse) is not bool:
        raise ValueError("Expected balanced routing, two summaries and bool reverse")
    _validate(x, gu, down, *route)
    if (
        not isinstance(schedule, SiTUExpertSchedule)
        or not schedule.joint_scatter
        or not schedule.scatter_input
        or schedule.dx_panel is None
        or schedule.adjoint
        not in ("paired", "paired_wide", "paired_fma", "paired_stream", "paired_panel")
    ):
        raise ValueError(
            "Use a paired joint scatter schedule with an explicit dX panel"
        )
    _, d, h = down.shape
    n, k = route[2].shape
    if (
        h != 128
        or d % 256
        or n % 128
        or k > 8
        or route[0].shape[1] % 128
        or n * k != route[0].numel()
    ):
        raise ValueError("Expected full balanced H128 slots")


@torch.library.custom_op(
    "rtx_experimental::situ_bank_peaks", mutates_args=(), device_types="cuda"
)
def _bank_peaks(
    x: torch.Tensor,
    sg: torch.Tensor,
    sd: torch.Tensor,
    pg: torch.Tensor,
    pd: torch.Tensor,
    experts: int,
    compiled: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_bank_peaks import MixedPeaks

    r, ones, routed, shared = _bank_peaks_fake(x, sg, sd, pg, pd, experts, compiled)
    if any(t.data_ptr() % 16 for t in (x, sg, sd, pg, pd)):
        raise ValueError("Expected 16-byte aligned SiTU banks")
    m, d = x.shape
    op = MixedPeaks(d, sd.shape[1], d, 0.5, compiled, True, experts)
    partial = r.new_empty(m + ones.numel() + 3 * op.summaries)
    launch(op, m, d, x, sg, sd, pg, pd, r, ones, partial, routed, shared)
    return r, ones, routed, shared


@_bank_peaks.register_fake
def _bank_peaks_fake(x, sg, sd, pg, pd, experts, compiled):
    from .experimental_situ_eden import _aligned, _check_buffers

    r, routed = _published_peaks_fake(x, pg, pd, experts, compiled)
    d, h = sd.shape
    _aligned(2 * h, d)
    if x.shape[1] != d or x.shape[0] + 2 * h + d + 3 * experts * d // 256 >= 2**31:
        raise ValueError("Invalid shared bank geometry")
    _check_buffers(
        x.device, [sg, sd], [((2 * h, d), torch.bfloat16), ((d, h), torch.bfloat16)]
    )
    return r, r.new_empty(2 * h + d), routed, torch.empty_like(routed)


def _published_banks(
    x,
    gu,
    down,
    route,
    peaks,
    sg,
    sd,
    *,
    schedule,
    shared_schedule,
    reverse=True,
    graph_cast=False,
    share_codes=True,
    early_quarters=4,
):
    """One input scan, optional token-order codes and an overlapping routed gate.

    The split only changes which stream packs each routed down tile. The shared
    pair is complete before the gate starts and keeps its original token order.
    """
    from .experimental_situ_eden import (
        _DENSE_FIELDS,
        _arguments,
        _DenseRotationPlan,
        _SiTU,
    )

    _validate_published(x, gu, down, route, peaks, schedule, reverse, graph_cast)
    _, dense = _arguments(x, sg, sd, 0.5, 16, False, shared_schedule)
    if not (
        dense.batch_draws
        and dense.joint_round
        and dense.joint_peaks
        and dense.linear_pack
        and dense.gate_path != "standard"
        and type(share_codes) is bool
    ):
        raise ValueError(
            "Expected native shared RHT16 schedule and boolean share_codes"
        )
    dense = _DenseRotationPlan(**{k: getattr(dense, k) for k in _DENSE_FIELDS})
    with torch.no_grad():
        r, ones, f, df = _bank_peaks(
            x, sg, sd, *peaks, gu.shape[0], torch.compiler.is_compiling()
        )
        packed = _published_grid(
            x,
            gu,
            down,
            r,
            f,
            route[2],
            schedule.dx_panel,
            schedule.down_panel,
            reverse,
            share_codes,
            early_quarters,
            schedule.gate if early_quarters != 4 else "",
        )
    # The grid first returns the routed operands and scatter, then optional
    # shared codes/scales, then the three outputs of the concurrent gate.
    end = 14 if share_codes else 12
    routed = _apply(
        x, gu, down, route, schedule, (r, f, *packed[:12], *packed[end:]), graph_cast=graph_cast
    )
    # Keep X as the differentiable input. Only detached operand preparation is shared.
    shared = _SiTU.apply(
        x,
        sg,
        sd,
        0.5,
        dense,
        False,
        None,
        None,
        None,
        None,
        "output",
        0,
        False,
        None,
        None,
        r,
        ones,
        df,
        *packed[12:end],
    )
    return (routed + shared.float()).bfloat16()


def _weight_factors(gu, down):
    e, d, _ = down.shape
    g, w = gu.flatten(0, 1), down.flatten(0, 1)
    f = _peaks(g.new_zeros((128, d)), g, w, 0.5, True, e)[2]
    return torch.stack((f[1], f[3]))


@torch.no_grad()
def _pack(gu, down, schedule, *, masters=None, rounds=None):
    outer = None
    if masters is not None:
        peaks = isinstance(schedule, SiTUExpertSchedule)
        outer = _cast_weights_(
            gu,
            down,
            *masters,
            peaks,
            rounds if rounds is not None else (4 if peaks else 1),
        )
    e, d, h = down.shape
    g, w = gu.flatten(0, 1), down.flatten(0, 1)
    if isinstance(schedule, MXFP8MoEConfig):
        return _run(
            (128, d, e, 128, 1, h), _config_key(schedule), "situ_train_pack", [g, w]
        )
    # Only the weight reductions survive. Input factors are microbatch-local.
    if outer is None:
        outer = _weight_factors(gu, down)
    return _pack_nv(g, w, e, schedule, outer)


def _pack_nv(g, w, e, schedule, outer):
    native = schedule.plan(rotation_size=16, square_weights=True).adjoint_path in (
        "strips",
        "strips_wide",
    )
    return (
        outer,
        *_square_weights(g, outer[:1], e, True, True, schedule.dx_panel),
        *_square_weights(w, outer[1:], e, False, native, schedule.down_panel),
    )


class _MXStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, ids, v, inv, key, g, sg, w, sw, wt, swt, gt, sgt):
        shape = (
            x.shape[0],
            x.shape[1],
            gu.shape[0],
            ids.shape[1],
            inv.shape[1],
            down.shape[2],
        )
        y, q, s, pre, out = _run(
            shape, key, "reuse_situ_product_forward", [x, g, w, ids, v, inv, sg, sw]
        )
        ctx.save_for_backward(x, wt, gt, ids, v, inv, q, s, pre, out, swt, sgt)
        ctx.shape, ctx.key = shape, key
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, wt, gt, ids, v, inv, *saved = ctx.saved_tensors
        dx, dg, dw, dv = _run(
            ctx.shape,
            ctx.key,
            "reuse_situ_product_backward",
            [x, wt, gt, ids, v, inv, dy.contiguous(), *saved],
        )
        _, d, e, _, _, h = ctx.shape
        return (dx, dg.view(e, 2 * h, d), dw.view(e, d, h), None, dv, None, None) + (
            None,
        ) * 8


def _apply(x, gu, down, route, schedule, packed, *, graph_cast=False):
    if len(route) != 3:
        raise ValueError("Expected balanced SiTU routing")
    if isinstance(schedule, MXFP8MoEConfig):
        _validate(x, gu, down, *route)
        return _MXStep.apply(x, gu, down, *route, _config_key(schedule), *packed)
    return _routed(
        x,
        gu,
        down,
        route,
        schedule=schedule,
        route_gradient="hidden",
        rotation_size=16,
        square_weights=True,
        graph_cast=graph_cast,
        weight_pack=packed,
    )


def _stamp(t):
    return t._version, t.data_ptr(), t.shape, t.stride(), t.dtype, t.device


class SiTUExpertStep:
    """Reuse both weight layouts across a single accumulation window.

    Enter outside torch.compile, then pass this callable to a compiled
    microbatch function. Each entry repacks current BF16 weights. Finish
    accumulation and leave the context before stepping the optimizer.
    The schedule selects NVFP4 square RHT16 or saved BF16-state MXFP8.
    NVFP4 dx_panel=None uses the full width throughout the window.
    """

    def __init__(self, gate_up_weight, down_weight, *, schedule):
        self._gu = gate_up_weight
        self._down = down_weight
        self._schedule = _schedule(self._gu, self._down, schedule)
        self._packed = None

    @contextmanager
    def from_masters(self, gate_up_master, down_master, *, rounds=None):
        """Copy FP32 masters to the two BF16 leaves at entry and pack them.

        Use the masters for optimizer state and checkpoints. Copy back explicitly
        before using the BF16 weights outside the next window after an update.
        NVFP4 collects the exact rounded maxima during the cast. MXFP8 needs
        only the cast. The optional rounds controls work per warp.
        """
        self._enter((gate_up_master, down_master), rounds)
        try:
            yield self
            self._check()
        finally:
            self._packed = None

    def __enter__(self):
        return self._enter(None, None)

    def _enter(self, masters, rounds):
        if self._packed is not None:
            raise RuntimeError("SiTU expert step is already active")
        if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Enter the training step outside compilation and inference"
            )
        _schedule(self._gu, self._down, self._schedule)
        self._packed = _pack(
            self._gu, self._down, self._schedule, masters=masters, rounds=rounds
        )
        self._versions = (_stamp(self._gu), _stamp(self._down))
        return self

    def _check(self):
        if self._versions != (_stamp(self._gu), _stamp(self._down)):
            raise RuntimeError("Expert weights changed during accumulation")

    def __exit__(self, exc_type, exc_value, traceback):
        self._packed = None
        if exc_type is None:
            self._check()

    @property
    def packed_bytes(self):
        return sum(t.nbytes for t in self._packed) if self._packed is not None else 0

    def __call__(self, x, route):
        if self._packed is None:
            raise RuntimeError("Use SiTUExpertStep inside its accumulation window")
        if not torch.compiler.is_compiling():
            self._check()
        return _apply(x, self._gu, self._down, route, self._schedule, self._packed)
