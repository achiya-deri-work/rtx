"""SM120 schedules for packed square MXFP8 attention.

One schedule per component. Index zero retains its Triton control. The
numerical policy (none, K fit, QK fit) is independent of scheduling.
"""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.library import custom_op

from . import _mxfp8_gain as control
from ._mxfp8_flash_attention import _launch_backward
from ._qk_mxfp8_attention import _launch_packed_backward
from ._qk_mxfp8_pv import _forward_outputs, _launch_pv
from ._qk_mxfp8_schedule import PANELS
from .attention import _check_arch
from .kernels.mx_attention_cute import (
    COMPILERS,
    Backward,
    Finish,
    Forward,
    Inverse,
    Pack,
    launch,
)


class Plan(NamedTuple):
    pack: int = 2
    forward: int = 9
    prepare: int = 2
    backward: int = 8
    inverse: int = 1


class Fwd(NamedTuple):
    warps: int
    stages: int
    rows: int
    defer_value: bool = False
    compiler: int = 0
    raster: int = 0
    prefetch: bool = True
    persistent: int = 0


class Bwd(NamedTuple):
    warps: int
    stages: int
    reload_mask: int = 0
    compiler: int = 0
    raster: int = 0
    group: int = 1
    vector_kv: bool = False
    prefetch_stats: bool = False
    stage_stats: bool = False
    ragged_stats: bool = False
    local_pairs: bool = False


class Packing(NamedTuple):
    warps: int
    interleave: bool = False
    compiler: int = 0


class Reconstruction(NamedTuple):
    rows: int
    unroll: int = 2
    interleave: bool = False


# The first seven forward and backward entries preserve the original
# experiment IDs. Table entries change scheduling, never the gain policy.
PACK = (None, Packing(4), Packing(8), Packing(2), Packing(8, True), Packing(8, True, 4))
FWD = (
    None,
    Fwd(4, 2, 16),
    Fwd(2, 2, 32),
    Fwd(4, 2, 32),
    Fwd(4, 3, 16),
    Fwd(2, 3, 32),
    Fwd(4, 1, 16),
    Fwd(8, 2, 16),
    Fwd(4, 2, 16, True),
    Fwd(4, 2, 32, True),
    Fwd(4, 3, 16, True),
    Fwd(4, 2, 16, True, 1),
    Fwd(4, 2, 32, True, 1),
    Fwd(4, 2, 16, True, 2),
    Fwd(4, 2, 16, True, 3),
    Fwd(4, 2, 16, True, 5),
    Fwd(4, 3, 32, True),
    Fwd(4, 2, 16, False, 1),
    Fwd(4, 2, 16, True, raster=1),
    Fwd(4, 2, 32, True, raster=1),
    Fwd(4, 2, 16, True, raster=4),
    Fwd(4, 2, 32, True, raster=4),
    Fwd(4, 2, 16, True, prefetch=False),
    Fwd(4, 2, 32, True, prefetch=False),
    Fwd(4, 2, 16, True, persistent=1),
    Fwd(4, 2, 32, True, persistent=1),
    Fwd(4, 2, 32, True, compiler=2),
    Fwd(2, 2, 32, True),
)
BWD = (
    None,
    Bwd(4, 2),
    Bwd(2, 2),
    Bwd(4, 3),
    Bwd(2, 3),
    Bwd(4, 1),
    Bwd(8, 2),
    Bwd(8, 3),
    Bwd(8, 2, 1),
    Bwd(8, 2, 3, 1),
    Bwd(8, 2, 3),
    Bwd(8, 2, 1, 1),
    Bwd(8, 3, 1),
    Bwd(8, 2, 7, 1),
    Bwd(8, 2, 5),
    Bwd(8, 2, 6),
    Bwd(8, 3, 3, 1),
    Bwd(8, 2, 1, 2),
    Bwd(8, 2, 1, 5),
    Bwd(8, 2, 1, raster=1, group=4),
    Bwd(8, 2, 3, 1, raster=1, group=4),
    Bwd(8, 2, 1, raster=1),
    Bwd(8, 2, 3, 1, raster=1),
    Bwd(8, 2, 1, raster=4, vector_kv=True),
    Bwd(8, 2, 3, 1, raster=4, vector_kv=True),
    Bwd(8, 2, 1, vector_kv=True),
    Bwd(8, 2, 3, 1, vector_kv=True),
    Bwd(8, 3, 1, raster=1, group=4),
    Bwd(8, 3, 3, 1, raster=1, group=4),
    Bwd(8, 2, 1, prefetch_stats=True),
    Bwd(8, 2, 3, 1, prefetch_stats=True),
    Bwd(8, 2, 1, raster=2, prefetch_stats=True),
    Bwd(8, 2, 1, raster=3, prefetch_stats=True),
    Bwd(8, 2, reload_mask=6, raster=3, prefetch_stats=True, stage_stats=True),
    Bwd(4, 2, 1, prefetch_stats=True),
    Bwd(4, 2, 3, 1),
    Bwd(8, 2, 1, raster=1, group=2, vector_kv=True),
    Bwd(8, 2, 3, 1, raster=1, group=2, vector_kv=True),
    Bwd(8, 2, 3, compiler=2),
    Bwd(8, 2, 1, raster=4, prefetch_stats=True),
    Bwd(8, 2, 6, compiler=2, raster=2, prefetch_stats=True, stage_stats=True),
    Bwd(8, 2, 1, raster=2, ragged_stats=True),
    Bwd(8, 2, 0, raster=4, ragged_stats=True),
    Bwd(8, 2, 0, raster=2, ragged_stats=True, local_pairs=True),
    Bwd(8, 2, 0, compiler=5, raster=2, ragged_stats=True, local_pairs=True),
)
ROWS = (
    None,
    Reconstruction(8),
    Reconstruction(16),
    Reconstruction(4),
    Reconstruction(8, 8),
    Reconstruction(8, 4),
    Reconstruction(16, interleave=True),
    Reconstruction(8, interleave=True),
)
CONTROL = Plan(0, 0, 0, 0, 0)
NATIVE = Plan()


def native_plan(d, rotary=True, *, hk=8, hq=8, causal=False, bound=0, batch=1, ragged_stats=True,
                window=(-1, -1)):
    if window != (-1, -1):
        # Fewer query rows limit work on partially covered panels. At D128
        # reloading K/V shortens live ranges; 4:1 GQA can finish KV locally.
        narrow = min(window) >= 0 and sum(window) < 512
        forward = (18 if causal else 8) if d == 128 else (8 if narrow else 9)
        if hq == hk:
            backward = (22 if causal else 13) if d == 128 else 29
        elif hq == 4 * hk and batch * bound >= 8192:
            backward = 20 if d == 128 else 36
        else:
            backward = 9 if d == 128 else 8
        return Plan(2, forward, 2, backward, int(rotary))
    # Seed the offline search only where there are enough independent
    # KV tiles to fill the GPU after grouping four heads into each CTA.
    if causal and 0 < bound <= 1024 and batch >= 16:
        if hq % (4 * hk) == 0:
            return Plan(2, 18 if d == 128 else 19, 2, 20 if d == 128 else 19, int(rotary))
        return Plan(2, 20 if d == 128 else 19, 2, 24 if d == 128 else 21, int(rotary))
    if hk == hq and not causal:
        if ragged_stats and d == 64 and hk == 16 and bound == 1024 and batch == 100:
            return Plan(2, 9, 4, 43, 6 if rotary else 0)
        if d == 64 and hk == 16 and bound == 512 and batch == 50:
            return Plan(2, 9, 2, 40, 2 if rotary else 0)
        if d == 64 and hk == 12 and bound == 512 and batch in (30, 60):
            return Plan(2, 9, 2, 33, int(rotary))
        return Plan(2, 8, 2, 30, int(rotary)) if d == 128 else Plan(2, 9, 2, 29, int(rotary))
    return Plan(2, 8, 2, 9, int(rotary)) if d == 128 else Plan(2, 9, 2, 8, int(rotary))


def describe(plan):
    """Record the exact geometry and compiler options behind an index."""
    result = {}
    for name, idx, choices in zip(Plan._fields, plan, (PACK, FWD, PACK, BWD, ROWS), strict=True):
        item = choices[idx]
        result[name] = (
            None
            if item is None
            else {**item._asdict(), "options": COMPILERS[getattr(item, "compiler", 0)].options()}
        )
    return result


def _check(plan):
    if len(plan) != 5 or any(
        type(i) is not int or not 0 <= i < len(opts) for i, opts in zip(plan, (PACK, FWD, PACK, BWD, ROWS))
    ):
        raise ValueError("invalid CuTe attention schedule")
    return Plan(*plan)


def _can_pack(x, tables=()):
    return x.data_ptr() % 8 == 0 and x.stride(0) % 4 == 0 and all(a.data_ptr() % 16 == 0 for a in tables)


def _pack(x, cu, bound, fit, warps, rotary=None):
    t, h, d = x.shape
    if not _can_pack(x, rotary[:3] if rotary else ()):
        warps = 0
    if not warps:
        if rotary is None:
            result = control.pack_gain(x, cu, bound) if fit else control.pack_mx_pv_value(x, cu, bound)
        else:
            w, s, c, eps, g = rotary
            fn = control._prologue if fit else control.square_forward
            result = fn(x, w.expand(h, d), s, c, eps, g, cu, bound)
        return (result[0].view(torch.uint8), *result[1:])
    spec = Packing(warps) if isinstance(warps, int) else warps
    data = x.new_empty(x.shape, dtype=torch.uint8)
    codes = data.new_empty((t, h, d // 32))
    extra = ()
    saved = ()
    eps = 1.0e-6
    query = False
    if rotary is not None:
        w, s, c, eps, g = rotary
        rstd = w.new_empty((t, h))
        saved = (rstd,)
        extra = (w, s, c, rstd)
        if g is not None:
            extra += (g,)
            query = True
    if fit:
        gain = x.new_empty((t, h), dtype=torch.float16)
        extra += (gain,)
        saved += (gain,)
    # Keep a view into interleaved QKV storage. No dense Q/K/V copies.
    src = x.as_strided(((t - 1) * x.stride(0) + h * d,), (1,))
    launch(
        Pack(
            h,
            d,
            x.stride(0),
            spec.warps,
            fit,
            rotary is not None,
            query,
            eps,
            compiler=spec.compiler,
            interleave=spec.interleave,
        ),
        t,
        bound,
        cu.numel() - 1,
        src,
        cu,
        data,
        codes,
        *extra,
    )
    return data, codes, *saved


def _attention(args, bound, causal, mode, schedule, gains, cu_k=None, packed_output=False, window=(-1, -1)):
    q, qs, k, ks, v, vs, cu = args
    if packed_output and (not schedule or mode):
        raise ValueError("row-scaled output requires native attention without gain fitting")
    if not schedule:
        return _launch_pv(
            q,
            qs,
            k,
            ks,
            v,
            vs,
            cu,
            cu,
            bound,
            q.size(-1) ** -0.5,
            causal,
            True,
            0,
            0,
            False,
            "bf16",
            gain_k=gains[0] if mode else None,
            gain_q=gains[1] if mode == 2 else None,
        )
    op = Forward(
        k.size(1),
        q.size(2),
        causal,
        mode,
        hq=q.size(1),
        cross=cu_k is not None,
        packed_output=packed_output,
        window=window,
        **FWD[schedule]._asdict(),
    )
    out = _forward_outputs(q, True, "mxfp8" if packed_output else "bf16")
    launch(op, q.size(0), bound, cu.numel() - 1, *args, *out, *gains, *((cu_k,) if cu_k is not None else ()))
    return out


def _check_heads(q, k, plan, mode, tables):
    h, hk = q.size(1), k.size(1)
    if plan.backward and h % (BWD[plan.backward].group * hk):
        raise ValueError("grouped backward requires GQA")
    if (h != 8 or hk not in (2, 8)) and (mode or not all(plan[:4]) or (tables and not plan.inverse)):
        raise ValueError("this head geometry requires native CuTe schedules")


def _validate_cross(cu, cu_k, bound_k, plan, mode):
    if (
        cu_k.shape != cu.shape
        or cu_k.dtype != torch.int32
        or cu_k.device != cu.device
        or not cu_k.is_contiguous()
        or not 0 < bound_k <= 8192
        or mode
        or not (plan.forward and plan.backward and plan.pack and plan.prepare)
    ):
        raise ValueError("expected independent packed offsets and native CuTe schedules")


def _tables(q, k, tables, eps, cross):
    if len(tables) != (6 if cross else 4):
        raise ValueError("expected affine, log gain and compact position tables")
    control._validate_prologue(q, *tables[:4], eps)
    if cross and any(
        x.shape != (k.size(0), k.size(2) // 2)
        or x.device != k.device
        or x.dtype != torch.float32
        or not x.is_contiguous()
        or x.requires_grad
        for x in tables[4:]
    ):
        raise ValueError("invalid memory RoPE tables")


def _validate(q, k, v, cu, bound, mode, causal, tables, eps, plan, cu_k=None, bound_k=0):
    if type(mode) is not int or mode not in (0, 1, 2):
        raise ValueError("expected no fit (0), K fit (1) or QK fit (2)")
    plan = _check(plan)
    if tables:
        _tables(q, k, tables, eps, cu_k is not None)
    if cu_k is not None:
        _validate_cross(cu, cu_k, bound_k, plan, mode)
    cu = control._validate(q, k, v, cu, bound, causal, cute=True, cu_k=cu_k, bound_k=bound_k)
    if cu.numel() > 65 and (not all(plan[:4]) or (tables and not plan.inverse)):
        raise ValueError("More than 64 slots require native CuTe schedules")
    _check_heads(q, k, plan, mode, tables)
    return cu, plan


@custom_op("rtx::study_cute_panels", mutates_args=(), device_types="cuda")
def _forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu: Tensor,
    bound: int,
    mode: int,
    causal: bool,
    tables: list[Tensor],
    eps: float,
    plan: list[int],
    cu_k: Tensor | None = None,
    bound_k: int = 0,
    packed_output: bool = False,
    left: int = -1,
    right: int = -1,
) -> list[Tensor]:
    _check_arch(q.device)
    cu, plan = _validate(q, k, v, cu, bound, mode, causal, tables, eps, plan, cu_k, bound_k)
    qr = kr = None
    if tables:
        w, g, s, c = tables[:4]
        qr = (w[0], s, c, eps, g.flatten())
        kr = (w[1], *tables[-2:], eps, None)
    warps = PACK[plan.pack]
    a = _pack(q, cu, bound, mode == 2, warps, qr)
    offsets, extent = (cu_k, bound_k) if cu_k is not None else (cu, bound)
    b = _pack(k, offsets, extent, mode > 0, warps, kr)
    data = (*a[:2], *b[:2], *_pack(v, offsets, extent, False, warps))
    gains = ([b[-1]] if mode else []) + ([a[-1]] if mode == 2 else [])
    out = _attention((*data, cu), bound, causal, mode, plan.forward, gains, cu_k, packed_output, (left, right))
    return [*out, *data, *gains, *([a[2], b[2]] if tables else [])]


@_forward.register_fake
def _fake(q, k, v, cu, bound, mode, causal, tables, eps, plan, cu_k=None, bound_k=0, packed_output=False, left=-1, right=-1):
    out = list(_forward_outputs(q, True, "mxfp8" if packed_output else "bf16"))
    for x in (q, k, v):
        out.extend(
            (
                x.new_empty(x.shape, dtype=torch.uint8),
                x.new_empty((*x.shape[:2], x.size(2) // 32), dtype=torch.uint8),
            )
        )
    out.extend(x.new_empty(x.shape[:2], dtype=torch.float16) for x in (k, q)[:mode])
    if tables:
        out.extend(x.new_empty(x.shape[:2], dtype=torch.float32) for x in (q, k))
    return out


def _prepare(dy, cu, state, bound, schedule):
    out, mx, _, q, qs = state[:5]
    t, h, d = q.shape
    y, ys = torch.empty_like(q), torch.empty_like(qs)
    delta, dq = torch.empty_like(mx), torch.empty_like(q, dtype=torch.float32)
    if schedule:
        spec = PACK[schedule]
        dy = dy.contiguous()
        if dy.data_ptr() % 8:
            dy = dy.clone()
        launch(
            Pack(h, d, h * d, spec.warps, grad=True, compiler=spec.compiler, interleave=spec.interleave),
            t,
            bound,
            cu.numel() - 1,
            dy,
            cu,
            y,
            ys,
            out,
            delta,
            dq,
        )
    else:
        from ._mxfp8_flash_attention import _pack_dout

        _pack_dout[((bound + 63) // 64, h, cu.numel() - 1)](
            dy, out, cu, y.view(torch.float8_e4m3fn), ys, delta, dq, t, *dy.stride(), h, d, 64, num_warps=4
        )
    return y, ys, delta, dq


def _grad(dy, cu, state, bound, mode, causal, plan, *, prepared=None, combined=False, cu_k=None, bound_k=0,
          destination=None, window=(-1, -1)):
    out, mx, inv, q, qs, k, ks, v, vs = state[:9]
    gains = state[9 : 9 + mode]
    gk = gains[0] if mode else None
    gq = gains[1] if mode == 2 else None
    t, _, d = q.shape
    if not plan.prepare and not plan.backward:
        return _launch_backward(
            dy, out, mx, inv, cu, cu, q, qs, k, ks, v, vs, bound, bound, causal, d**-0.5, gain_q=gq, gain_k=gk
        )
    y, ys, delta, dq = _prepare(dy, cu, state, bound, plan.prepare) if prepared is None else prepared
    if not plan.backward:
        return _launch_packed_backward(
            q,
            qs,
            k,
            ks,
            None,
            None,
            out,
            mx,
            inv,
            cu,
            cu,
            bound,
            d**-0.5,
            bound,
            mx_dp=True,
            do_square=True,
            v_payload=v.view(torch.float8_e4m3fn),
            v_scales=vs,
            mx_ds=True,
            mx_dv=True,
            qk_square=True,
            schedule=PANELS,
            causal=causal,
            projection_state=(y.view(torch.float8_e4m3fn), ys, delta, dq),
            gain_q=gq,
            gain_k=gk,
        )
    cross = cu_k is not None
    spec = BWD[plan.backward]
    direct = k.size(1) * spec.group == q.size(1)
    op = Backward(
        k.size(1), d, causal, mode, hq=q.size(1), cross=cross, combined=combined and direct,
        window=window, **spec._asdict()
    )

    def write():
        return (
            torch.empty_like(k, dtype=torch.bfloat16) if direct else torch.zeros_like(k, dtype=torch.float32)
        )

    prefix = 0 if cross else q.size(1)
    if destination is not None and (
        not combined or not direct or cross or destination.shape != (t, prefix + 2 * k.size(1), d)
        or destination.device != q.device or destination.dtype != torch.bfloat16
        or not destination.is_contiguous()
    ):
        raise ValueError("Expected a contiguous combined QKV gradient destination")
    if combined and direct:
        dk = dv = destination if destination is not None else q.new_empty(
            (k.size(0), prefix + 2 * k.size(1), d), dtype=torch.bfloat16
        )
    else:
        dk, dv = write(), write()
    launch(
        op,
        t,
        bound_k if cross else bound,
        cu.numel() - 1,
        q,
        qs,
        k,
        ks,
        v,
        vs,
        cu,
        mx,
        inv,
        y,
        ys,
        delta,
        dq,
        dk,
        dv,
        *gains,
        *((cu_k,) if cross else ()),
    )
    if combined:
        if direct:
            return dq, dk, None
        # Ungrouped GQA must finish the FP32 atomic reductions first.
        joint = q.new_empty((k.size(0), prefix + 2 * k.size(1), d), dtype=torch.bfloat16)
        joint[:, prefix : prefix + k.size(1)].copy_(dk)
        joint[:, prefix + k.size(1) :].copy_(dv)
        return dq, joint, None
    return dq, dk.bfloat16(), dv.bfloat16()


def _inverse(dq, dk, tables, state, schedule, *, combined=False, projected=False):
    w, g, s, c = tables
    q, qs, k, ks = state[3:7]
    qr, kr = state[-2:]
    args = (dq, dk, w, g, s, c, q, qs, qr, k, ks, kr)
    if not schedule:
        return control._pair_backward(*args)
    t, hk, d = k.shape
    rows, unroll, interleave = ROWS[schedule]
    dxq = dk if combined else torch.empty_like(dq, dtype=torch.bfloat16)
    dxk = dk if projected else torch.empty_like(dk)
    partial = w.new_empty(((t + rows - 1) // rows, q.size(1) + hk, d))
    launch(
        Inverse(hk, d, rows, hq=q.size(1), unroll=unroll, combined=combined, interleave=interleave),
        t,
        1,
        1,
        *args,
        dxq,
        dxk,
        partial,
    )
    if projected:
        return dxq, dxk, partial
    dw, dg = torch.empty_like(w), torch.empty_like(g)
    launch(Finish(hk, d, hq=q.size(1)), t, 1, 1, partial.sum(0), w, g, dw, dg)
    return dxq, dxk, dw, dg


def _check_backward(dy, cu, state, tables, bound, mode, plan, *, prepared=False, cu_k=None, bound_k=0):
    plan = _check(plan)
    _check_arch(dy.device)
    if cu_k is not None:
        _validate_cross(cu, cu_k, bound_k, plan, mode)
    if mode not in (0, 1, 2) or len(state) != 9 + mode + 2 * bool(tables):
        raise ValueError("invalid saved state length")
    out, mx, inv, q, qs, k, ks, v, vs = state[:9]
    if (
        not control.projected_layout(
            q,
            k,
            cu.numel() - 1,
            bound,
            bound_k if cu_k is not None else bound,
            independent=cu_k is not None,
            cute=True,
        )
        or cu.ndim != 1
        or cu.dtype != torch.int32
        or dy.shape != q.shape
        or dy.dtype != (torch.float32 if prepared else torch.bfloat16)
        or (not prepared and (out.shape != dy.shape or out.dtype != dy.dtype))
        or k.shape != v.shape
        or mx.shape != (q.size(1), q.size(0))
        or mx.shape != inv.shape
        or mx.dtype != torch.float32
        or inv.dtype != mx.dtype
        or qs.shape != (*q.shape[:2], q.size(2) // 32)
        or ks.shape != (*k.shape[:2], k.size(2) // 32)
        or ks.shape != vs.shape
        or any(x.dtype != torch.uint8 for x in (q, qs, k, ks, v, vs))
        or any(
            x.device != dy.device or not x.is_contiguous()
            for x in (*state[1 if prepared else 0 :], cu, *tables)
        )
        or any(
            f.shape != x.shape[:2] or f.dtype != torch.float16 for x, f in zip((k, q), state[9 : 9 + mode])
        )
    ):
        raise ValueError("invalid saved CuTe state")
    if cu.numel() > 65 and (not all(plan[:4]) or (tables and not plan.inverse)):
        raise ValueError("More than 64 slots require native CuTe schedules")
    _check_heads(q, k, plan, mode, tables)
    if tables:
        _tables(q, k, tables, 1.0, cu_k is not None)
        if any(r.shape != x.shape[:2] or r.dtype != torch.float32 for r, x in zip(state[-2:], (q, k))):
            raise ValueError("invalid inverse RMS state")
    return plan


@custom_op("rtx::study_cute_panels_backward", mutates_args=(), device_types="cuda")
def _backward(
    dy: Tensor,
    cu: Tensor,
    state: list[Tensor],
    tables: list[Tensor],
    bound: int,
    mode: int,
    causal: bool,
    plan: list[int],
    cu_k: Tensor | None = None,
    bound_k: int = 0,
    left: int = -1,
    right: int = -1,
) -> list[Tensor]:
    plan = _check_backward(dy, cu, state, tables, bound, mode, plan, cu_k=cu_k, bound_k=bound_k)
    with torch.cuda.device(dy.device):
        dq, dk, dv = _grad(dy, cu, state, bound, mode, causal, plan, cu_k=cu_k, bound_k=bound_k, window=(left, right))
        if tables and cu_k is not None:
            from ._mxfp8_cute_projected import _cross_inverse

            if not plan.inverse:
                raise ValueError("Cross-attention requires a native inverse schedule")
            dxq, dxk, partial = _cross_inverse(dq, dk, tables, state, plan.inverse, False)
            w, gain = tables[:2]
            t, h, d = dq.shape
            hk = dk.size(1)
            rows = ROWS[plan.inverse].rows
            cut = ((t + rows - 1) // rows) * h
            q = partial[:cut].view(-1, h, d).sum(0) * gain.flatten().exp()[:, None]
            k = partial[cut:].view(-1, hk, d).sum(0)
            dw = torch.stack((q.sum(0), k.sum(0))).view_as(w)
            dg = (q * w[0]).sum(1).view_as(gain)
            return [dxq, dxk, dv, dw, dg]
        if tables:
            dxq, dxk, dw, dg = _inverse(dq, dk, tables, state, plan.inverse)
            return [dxq, dxk, dv, dw, dg]
        return [dq.bfloat16(), dk, dv]


@_backward.register_fake
def _fake_backward(dy, cu, state, tables, bound, mode, causal, plan, cu_k=None, bound_k=0, left=-1, right=-1):
    return [dy.new_empty(x.shape) for x in state[3:9:2]] + [torch.empty_like(x) for x in tables[:2]]


class _Study(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu, bound, mode, causal, eps, plan, cu_k, bound_k, window, *tables):
        ctx.window = window
        state = _forward(q, k, v, cu, bound, mode, causal, list(tables), eps, list(plan), cu_k, bound_k, False, *window)
        ctx.save_for_backward(cu, cu_k, *tables, *state)
        ctx.opts = bound, mode, causal, list(plan)
        ctx.bound_k = bound_k
        ctx.nt = len(tables)
        return state[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        cu, cu_k, *tensors = ctx.saved_tensors
        grads = _backward(dy, cu, tensors[ctx.nt :], tensors[: ctx.nt], *ctx.opts, cu_k, ctx.bound_k, *ctx.window)
        return (
            *grads[:3],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *grads[3:],
            *((None,) * max(ctx.nt - 2, 0)),
        )


@torch.compiler.allow_in_graph
def _apply(q, k, v, cu, bound, mode, causal, eps, plan, cu_k, bound_k, *tables, window=(-1, -1)):
    if window != (-1, -1) and not (plan[1] and plan[3]):
        raise ValueError("sliding windows require native CuTe forward and backward schedules")
    return _Study.apply(q, k, v, cu, bound, mode, causal, eps, plan, cu_k, bound_k, window, *tables)


def attention(
    q, k, v, cu, bound, *, mode=0, causal=False, tables=(), eps=1.0e-6, plan=None, cu_k=None, bound_k=0, window=(-1, -1)
):
    """Packed attention with optional affine, log gain and fixed self-attention RoPE."""
    if cu_k is not None:
        if tables or mode:
            raise ValueError("independent RoPE requires the projected attention path")
        if plan is not None and _check(plan) == CONTROL:
            if window != (-1, -1):
                raise ValueError("sliding windows require native CuTe schedules")
            import math

            from ._mxfp8_flash_attention import panels

            cu = control._validate(q, k, v, cu, bound, causal, cu_k=cu_k, bound_k=bound_k)
            return panels(q, k, v, cu, cu_k.contiguous(), bound, bound_k, causal, 1 / math.sqrt(q.size(2)))
    if plan is None:
        plan = native_plan(
            q.size(-1),
            bool(tables),
            hk=k.size(1),
            hq=q.size(1),
            causal=causal,
            bound=max(bound, bound_k),
            batch=cu.numel() - 1,
            ragged_stats=cu_k is None and not mode,
            window=window,
        )
    cu, plan = _validate(q, k, v, cu, bound, mode, causal, tables, eps, plan, cu_k, bound_k)
    return _apply(q, k, v, cu, bound, mode, causal, eps, tuple(plan), cu_k, bound_k, *tables, window=window)
