"""Pre-normalized projections over optimizer-owned packed weights."""

import hashlib
import json
import math
import os
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic

import torch
from torch import nn

from ._linear import Matrix, Part, Stack, _Join, _panels, mx_product
from ._tuning import _measure, _write


def _pack_buffers(x, nv, transpose):
    m, k = x.shape
    storage_m = m if nv else (m + 31) // 32 * 32
    values = torch.uint8 if nv else torch.float8_e4m3fn
    vector = 2 if nv else 1
    group = 16 if nv else 32
    q = x.new_empty((m, k // vector), dtype=values)
    s = x.new_empty((m, k // group), dtype=torch.uint8)
    qt = x.new_empty((k, storage_m // vector) if transpose else (0,), dtype=values)
    st = x.new_empty((k, storage_m // group) if transpose else (0,), dtype=torch.uint8)
    return [
        q,
        s,
        qt,
        st,
        x.new_empty(2 if nv else 0, dtype=torch.float32),
        x.new_empty(m, dtype=torch.float32),
    ]


def _pack_options(k, nv, transpose):
    """(pack row tile, pack column tile, warps, row-stat tile)."""
    rows = 16 if nv or not transpose else 32
    options = [(rows, 128, 4, 1)]
    width = 1 << (k - 1).bit_length()
    if width <= (512 if nv else 1024):
        options += [(rows, width, 4, 0), (rows, width, 8, 0)]
    options += [(rows * 2, 64, 4, 1), (rows, 64, 4, 4), (rows, 256, 8, 1)]
    return tuple(options)


def _launch_pack(x, w, eps, nv, transpose, out, option):
    import triton

    from ..kernels.prenorm import inverse_rms, pack_both

    m, k = x.shape
    tm, tk, warps, stats = option
    q, s, qt, st, factors, rms = out
    if stats:
        inverse_rms[(triton.cdiv(m, stats),)](
            x,
            rms,
            m,
            k,
            eps,
            stats,
            triton.next_power_of_2(k),
            num_warps=4,
            enable_fp_fusion=False,
        )
    pack_both[(triton.cdiv(m, tm), triton.cdiv(k, tk))](
        x,
        w,
        rms,
        q,
        s,
        qt,
        st,
        factors,
        m,
        k,
        m if nv else triton.cdiv(m, 32) * 32,
        eps,
        nv,
        not stats,
        transpose,
        tm,
        tk,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def _compare_packs(reference, output):
    # The inverse RMS reduction tree can move values across a rounding tie.
    for expected, test in zip(reference[:4], output[:4], strict=True):
        if (
            expected.numel()
            and (expected.view(torch.uint8) != test.view(torch.uint8)).float().mean().item() > 0.002
        ):
            return False
    return torch.allclose(reference[5], output[5], atol=2e-6, rtol=2e-6)


_TUNING_LOCK = Lock()
_PACK_WINNERS = OrderedDict()


@lru_cache(maxsize=16)
def _device_key(index):
    import triton

    d = torch.cuda.get_device_properties(index)
    return (
        d.name,
        d.major,
        d.minor,
        d.multi_processor_count,
        torch.version.cuda,
        torch.__version__,
        triton.__version__,
    )


def _choose_pack(x, w, eps, nv, transpose, out, mode, root, trials, seconds, behavior):
    options = _pack_options(x.size(1), nv, transpose)
    if mode == "off":
        return options[0]
    context = (
        3,
        tuple(x.shape),
        nv,
        transpose,
        eps,
        _device_key(x.device.index),
        options,
    )
    key = (context, root, trials, seconds, behavior, mode)
    if torch.cuda.is_current_stream_capturing():
        return _PACK_WINNERS.get(key, options[0])
    with _TUNING_LOCK:
        if key in _PACK_WINNERS:
            _PACK_WINNERS.move_to_end(key)
            return _PACK_WINNERS[key]
        token = hashlib.sha256(repr(context).encode()).hexdigest()
        directory = (
            Path(root)
            if root
            else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rtx"
        )
        path = directory / "optimizer" / "prenorm" / (token + ".json")
        winner = None
        if behavior == "reuse" or mode == "cache":
            try:
                record = json.loads(path.read_text())
                index, times = record["winner"], record["median_us"]
                if (
                    type(index) is int
                    and 0 <= index < len(options)
                    and str(index) in times
                    and record["budget"] >= min(trials, len(options))
                ):
                    winner = index
            except (OSError, TypeError, ValueError, KeyError):
                pass
        if winner is None and mode != "cache":
            winner = _time_pack(x, w, eps, nv, transpose, out, trials, seconds, options, path)
        option = options[winner if winner is not None else 0]
        _PACK_WINNERS[key] = option
        if len(_PACK_WINNERS) > 256:
            _PACK_WINNERS.popitem(last=False)
        return option


def _time_pack(x, w, eps, nv, transpose, out, trials, seconds, options, path):
    from triton.runtime.errors import OutOfResources

    start = monotonic()
    times, rejected = {}, {}
    ref = _pack_buffers(x, nv, transpose)
    _launch_pack(x, w, eps, nv, transpose, ref, options[0])
    parent = torch.cuda.current_stream(x.device)
    stream = torch.cuda.Stream(device=x.device)
    stream.wait_stream(parent)
    steps = 16
    with torch.cuda.stream(stream):
        for index, option in enumerate(options[:trials]):
            if index and monotonic() - start >= seconds:
                break

            def run(option=option):
                _launch_pack(x, w, eps, nv, transpose, out, option)

            try:
                run()
                if index and not _compare_packs(ref, out):
                    rejected[index] = "packed bytes or inverse RMS differ"
                    continue
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for _ in range(steps):
                        run()
                graph.replay()
                times[index] = _measure(graph.replay, repeats=7) / steps
            except OutOfResources as exc:
                if not index:
                    raise
                rejected[index] = str(exc)
    parent.wait_stream(stream)
    winner = min(times, key=times.__getitem__)
    _write(
        path,
        {
            "winner": winner,
            "median_us": times,
            "rejected": rejected,
            "budget": trials,
            "options": options,
            "seconds": monotonic() - start,
            "steps_per_replay": steps,
        },
    )
    return winner


@torch.library.custom_op("rtx::optim_prenorm_pack", mutates_args=(), device_types="cuda")
def _pack(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    nv: bool,
    transpose: bool,
    mode: str,
    root: str,
    trials: int,
    seconds: float,
    behavior: str,
) -> list[torch.Tensor]:
    out = _pack_buffers(x, nv, transpose)
    with torch.cuda.device(x.device):
        option = _choose_pack(x, w, eps, nv, transpose, out, mode, root, trials, seconds, behavior)
        _launch_pack(x, w, eps, nv, transpose, out, option)
    q, s, qt, st, factors, inv = out
    dtype = torch.float8_e4m3fn if nv else torch.float8_e8m0fnu
    return [q, s.view(dtype), qt, st.view(dtype), factors, inv]


@_pack.register_fake
def _pack_fake(x, w, eps, nv, transpose, mode, root, trials, seconds, behavior):
    q, s, qt, st, factors, inv = _pack_buffers(x, nv, transpose)
    dtype = torch.float8_e4m3fn if nv else torch.float8_e8m0fnu
    return [q, s.view(dtype), qt, st.view(dtype), factors, inv]


@torch.library.custom_op("rtx::optim_prenorm_backward", mutates_args=(), device_types="cuda")
def _norm_vjp(
    x: torch.Tensor,
    w: torch.Tensor,
    inv: torch.Tensor,
    dz: torch.Tensor,
    need_x: bool,
    need_gain: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    import triton

    from ..kernels.prenorm import (
        norm_dgain_part,
        norm_dgain_sum,
        norm_dx,
        norm_dx_dgain_part,
    )

    dx, dg = _norm_vjp_fake(x, w, inv, dz, need_x, need_gain)
    m, k = x.shape
    with torch.cuda.device(x.device):
        # Fusing saves a second X/dZ read once the pair outgrows L2.
        # Small batches benefit from the parallelism of the two grids.
        joint = need_x and need_gain and k == 1024 and m >= 32768 and m % 64 == 0
        if need_x and not joint:
            norm_dx[(m,)](
                x, w, inv, dz, dx, m, k, triton.next_power_of_2(k), num_warps=4, enable_fp_fusion=False
            )
        if need_gain:
            tile_m, tile_k = (64 if joint else 128), 32
            parts = triton.cdiv(m, tile_m)
            partial = x.new_empty((parts, k), dtype=torch.float32) if parts > 1 else dg
            if joint:
                norm_dx_dgain_part[(parts,)](
                    x, w, inv, dz, dx, partial, k, tile_m,
                    num_warps=4, num_stages=2, enable_fp_fusion=False,
                )
            else:
                norm_dgain_part[(parts, triton.cdiv(k, tile_k))](
                    x, inv, dz, partial, m, k, tile_m, tile_k,
                    num_warps=4, enable_fp_fusion=False,
                )
            if parts > 1:
                norm_dgain_sum[(triton.cdiv(k, tile_k),)](
                    partial,
                    dg,
                    parts,
                    k,
                    min(128, triton.next_power_of_2(parts)),
                    tile_k,
                    num_warps=4,
                )
    return dx, dg


@_norm_vjp.register_fake
def _norm_vjp_fake(x, w, inv, dz, need_x, need_gain):
    dx = torch.empty_like(x) if need_x else x.new_empty(0)
    dg = torch.empty_like(w) if need_gain else w.new_empty(0)
    return dx, dg


def _mx_gemm(a, b, sa, sb, k, key):
    from ..fp8 import _mxfp8_linear_prequantized_op

    return _mxfp8_linear_prequantized_op(
        a,
        b,
        sa,
        sb,
        a.size(0),
        b.size(0),
        k,
        "row_major",
        "row_major",
        key,
    )


@torch.library.custom_op("rtx::optim_prenorm_mx_axes", mutates_args=(), device_types="cuda")
def _mx_axes(dy: torch.Tensor, mode: str, need_row: bool) -> list[torch.Tensor]:
    from dataclasses import replace

    from .._moe_prepared import DEFAULT_QUANT, prepare

    a = dy.unsqueeze(0)
    orientations = (
        ((a, "row", False), (a, "transpose", False)) if need_row else ((a, "transpose", False),)
    )
    packed = prepare(orientations, replace(DEFAULT_QUANT, scale_layout="row_major"), transpose_mode=mode)
    return [value[0] for pair in packed for value in pair]


@_mx_axes.register_fake
def _mx_axes_fake(dy, mode, need_row):
    m, n = dy.shape
    padded_m = (m + 31) // 32 * 32
    packed = [
        dy.new_empty((n, padded_m), dtype=torch.float8_e4m3fn),
        dy.new_empty((n, padded_m // 32), dtype=torch.float8_e8m0fnu),
    ]
    if need_row:
        return [
            dy.new_empty((m, n), dtype=torch.float8_e4m3fn),
            dy.new_empty((m, n // 32), dtype=torch.float8_e8m0fnu),
            *packed,
        ]
    return packed


def _mx_vjp(dy, qt, st, tq, ts, mode, key, need_norm, need_weight):
    dx, dw = None, None
    if need_weight:
        *row, at, ast = _mx_axes(dy, mode, need_norm)
        dw = _mx_gemm(at, qt, ast, st, dy.size(0), key)
        if need_norm:
            dx = _mx_gemm(row[0], tq, row[1], ts, dy.size(1), key)
    elif need_norm:
        dx = mx_product(dy, tq, ts, key)
    return dx, dw


def _nv_vjp(dy, qt, st, tq, ts, tiles, need_norm, need_weight):
    from ..experimental_direct_projection import _direct_axes

    draws = torch.rand(dy.numel() // 8 + 256, device=dy.device, dtype=torch.float32)
    axes = _direct_axes(dy, draws[256:], [])
    return _nv_products(axes, qt, st, tq, ts, tiles, need_norm, need_weight)


def _nv_products(axes, qt, st, tq, ts, tiles, need_norm, need_weight):
    from ..experimental_direct_projection import _direct_products, _gemm

    qx, ax, qw, aw, fx, fw = axes
    dx_inputs, dw_inputs = [qx, tq, ax, ts, fx], [qw, qt, aw, st, fw]
    if tiles[3] != "serial" and need_norm and need_weight:
        return _direct_products(dx_inputs, dw_inputs, tiles[1], tiles[2], tiles[3] == "dx_first")
    return (
        _gemm(*dx_inputs, tiles[1]) if need_norm else None,
        _gemm(*dw_inputs, tiles[2]) if need_weight else None,
    )


class _RMSNormProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, edge, q, s, tq, ts, eps, nv, mx, tiles, transpose_mode, tuning):
        from ..experimental_direct_projection import _gemm

        need_x, need_gain, need_weight = ctx.needs_input_grad[:3]
        a, sc, at, st, factors, inv = _pack(x, w, eps, nv, need_weight, *tuning)
        # Keep the residual-stream alias, the gain, and one FP32 inverse RMS per row.
        ctx.save_for_backward(
            x if need_x or need_gain else None,
            w if need_x or need_gain else None,
            inv if need_x or need_gain else None,
            at if need_weight else None,
            st if need_weight else None,
            tq if need_x or need_gain else None,
            ts if need_x or need_gain else None,
        )
        ctx.nv, ctx.mx, ctx.tiles, ctx.transpose_mode = nv, mx[1], tiles, transpose_mode
        if nv:
            if isinstance(tiles[0], tuple):
                return _panels(a, q, sc, s, factors, *tiles[0])
            return _gemm(a, q, sc, s, factors, tiles[0])
        return _mx_gemm(a, q, sc, s, x.size(1), mx[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, w, inv, qt, st, tq, ts = ctx.saved_tensors
        need_x, need_gain, need_weight = ctx.needs_input_grad[:3]
        need_norm = need_x or need_gain
        dy = dy.contiguous()
        if ctx.nv:
            dz, dw = _nv_vjp(dy, qt, st, tq, ts, ctx.tiles, need_norm, need_weight)
        else:
            dz, dw = _mx_vjp(dy, qt, st, tq, ts, ctx.transpose_mode, ctx.mx, need_norm, need_weight)
        dx, dg = _norm_vjp(x, w, inv, dz, need_x, need_gain) if need_norm else (None, None)
        return (dx if need_x else None, dg if need_gain else None, dw) + (None,) * 10


def _tuning_args(unit, autotune):
    from ..autotune.effort import AutotunePolicy

    search = getattr(unit, "search", None)
    root = str(search.root) if search is not None and search.root is not None else ""
    if autotune is None:
        mode = search.mode if search is not None else "off"
        policy = search.policy if search is not None else None
    elif autotune in ("off", "cache"):
        mode, policy = autotune, None
    elif autotune in ("quick", "balanced", "thorough", "extensive"):
        mode, policy = "balanced", AutotunePolicy.preset(autotune)
    else:
        raise ValueError("Invalid RMSNorm packing autotune effort")
    return (
        mode,
        root,
        policy.max_trials if policy is not None else 0,
        float(policy.max_seconds) if policy is not None else 0.0,
        policy.cache_behavior if policy is not None else "reuse",
    )


def _projection_entry(projection, start, count):
    from ._layers import Attention

    if isinstance(projection, nn.Module):
        projection = getattr(projection, "_rtx_owned", getattr(projection, "product", None))
    if isinstance(projection, Attention):
        parts = projection.products[:3]
        if not all(isinstance(t, Part) for t in parts) or any(
            t.stack is not parts[0].stack for t in parts
        ):
            raise ValueError("Expected a joint optimizer-owned QKV projection")
        projection = parts[0].stack
    if isinstance(projection, Part):
        if start != 0 or count not in (None, 1):
            raise ValueError("A single projection does not accept a stack range")
        start, count, projection = projection.i, 1, projection.stack
    if not isinstance(projection, Matrix) or projection.kind not in ("direct", "mxfp8"):
        raise ValueError("RMSNorm projection needs optimizer-owned direct NVFP4 or MXFP8 weights")
    q, s, tq, ts = projection.data
    if isinstance(projection, Stack):
        total = len(projection.edges)
        count = total - start if count is None else count
        if not (0 <= start < total and 1 <= count <= total - start):
            raise ValueError("Invalid packed projection stack range")
        edges = projection.edges[start : start + count]
        edge = edges[0] if count == 1 else _Join.apply(*edges)
        if count != total:
            lo = sum(projection.widths[:start])
            hi = lo + edge.size(0)
            q, s = q[lo:hi], s[lo:hi]
            if projection.kind == "direct":
                tq = tq[:, lo // 2 : hi // 2].contiguous()
                ts = ts.view(ts.size(0) // 128, -1, 1024)
                ts = ts[:, lo // 128 : hi // 128].contiguous().view(ts.size(0) * 128, -1)
            else:
                tq = tq[:, lo:hi].contiguous()
                ts = ts[:, lo // 32 : hi // 32].contiguous()
    else:
        if start != 0 or count not in (None, 1):
            raise ValueError("A single projection does not accept a stack range")
        if projection.interleave:
            raise ValueError("RMSNorm projection needs a non-interleaved linear weight")
        edge = projection.edge
    return projection, edge, (q, s, tq, ts)


def rmsnorm_linear(x, projection, norm_weight, eps=1e-5, *, start=0, count=None, autotune=None):
    """Project an FP32 RMS-normalized BF16 residual directly from packed operands.

    Pass an optimizer-owned linear, joint QKV attention module or packed Stack. For a stack,
    `start` and `count` select the logical projection range.
    """
    return _project_norm(x, projection, norm_weight, eps, start=start, count=count, autotune=autotune)


def _project_norm(x, projection, norm_weight, eps, *, start=0, count=None, autotune=None, packed=None):
    unit, edge, data = _projection_entry(projection, start, count)
    k = edge.size(1)
    if (
        x.ndim < 1
        or x.size(-1) != k
        or x.dtype != torch.bfloat16
        or x.device != edge.device
        or not x.is_contiguous()
        or norm_weight.shape != (k,)
        or norm_weight.dtype != torch.float32
        or norm_weight.device != x.device
        or not norm_weight.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous BF16 residual input and a matching contiguous FP32 RMSNorm gain"
        )
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected a positive finite RMSNorm epsilon")
    a = x.view(-1, k)
    m, n = a.size(0), edge.size(0)
    if m == 0 or max(m * k, m * n, n * k) >= 2**31:
        raise ValueError("RMSNorm projection requires nonempty operands with 32-bit indexing")
    nv = unit.kind == "direct"
    real_rows = m
    if nv:
        from ._linear import _direct_input

        a = _direct_input(a, n)
        m = a.size(0)
    tuning = _tuning_args(unit, autotune)
    schedule = unit.tiles if nv else (unit.mx, unit.mx, unit.mode)

    def project(value, weight, option):
        mx = (unit.mx, unit.mx) if nv else option[:2]
        return _RMSNormProjection.apply(
            value,
            norm_weight,
            weight,
            *data,
            eps,
            nv,
            mx,
            option if nv else unit.tiles,
            unit.mode if nv else option[2],
            tuning,
        )

    if hasattr(unit, "prenorm") and autotune is None:
        target = unit.prenorm
        if torch.compiler.is_compiling() or target.search.mode == "off":
            schedule = target.search.by_shape.get((m, a.requires_grad, n, k), schedule)
        elif torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
            leaf = edge.detach().requires_grad_()
            schedule = target.search.select(
                target,
                a,
                schedule,
                lambda value, option, route: project(value, leaf, option),
                joined=leaf,
            )
    if packed is not None:
        # Only the measured packed Edu training layout uses the fused adjoint.
        # Padded inputs and frozen edges keep the ordinary projection contract.
        if (
            nv and (m, n, k) == (51200, 3072, 1024) and real_rows == m
            and torch.is_grad_enabled() and a.requires_grad and norm_weight.requires_grad
            and edge.requires_grad and packed[-1] in ((2, 9, 4, 41, 6), (2, 9, 4, 43, 6), (2, 9, 4, 44, 6))
        ):
            from . import _packed_qkv

            return _packed_qkv.apply(a, norm_weight, edge, *data, eps, schedule, tuning, *packed)
        from .._mxfp8_cute_batch import packed_qkv

        return packed_qkv(project(a, edge, schedule)[:real_rows].view(real_rows, -1, 64), *packed)
    y = project(a, edge, schedule)
    return (y[:real_rows] if real_rows != m else y).view(*x.shape[:-1], n)


class RMSNormLinear(nn.Module):
    """Compose a linear module with a trainable FP32 RMSNorm gain."""

    def __init__(self, projection: nn.Module, *, eps: float = 1e-5, autotune: str | None = None):
        super().__init__()
        self.projection = projection
        self.eps = eps
        self.autotune = autotune
        self.weight = nn.Parameter(
            torch.ones(
                projection.in_features,
                dtype=torch.float32,
                device=projection.weight.device,
            )
        )

    def _apply(self, fn, recurse=True):
        if recurse:
            self.projection._apply(fn)

        def keep_fp32(t):
            target = fn(t)
            if target.is_meta or t.is_meta:
                return target.float()
            return t.to(device=target.device, dtype=torch.float32)

        return super()._apply(keep_fp32, recurse=False)

    def forward(self, x):
        if hasattr(self.projection, "_rtx_owned") or hasattr(self.projection, "product"):
            return rmsnorm_linear(x, self.projection, self.weight, self.eps, autotune=self.autotune)
        normalized = torch.nn.functional.rms_norm(x.float(), (x.size(-1),), self.weight, self.eps)
        return self.projection(normalized.to(x.dtype))
