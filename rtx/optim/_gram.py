"""Batched Muon on logical matrices, retaining physical expert storage order."""

import math
from collections import defaultdict

import torch

from ..kernels.expert_gram_sym import SymGram
from ..kernels.expert_muon import FullMomentum, FullPublish, NormalizeBF16
from ..kernels.expert_muon_apply import BF16Apply
from ..kernels.mxfp8_saved import launch


def normalize(x, norm=None):
    batch, rows, cols = x.shape
    if norm is None:
        norm = torch.linalg.vector_norm(
            x.mT if rows > cols else x, dim=(-1, -2), keepdim=True
        ).clamp_min_(1e-7)
    launch(NormalizeBF16(rows * cols), batch, 1, x.view(torch.int32), norm)


def symmetric(
    x,
    master,
    out,
    rates,
    steps=5,
    *,
    writer=None,
    peaks=None,
    gram=None,
    normalized=False,
    segment=0,
    apply=None,
    poly=None,
):
    """Five exact NS steps with private BF16 symmetric Gram and polynomial tiles.

    A down bank stays tall. Each matrix's smaller dimension indexes its Gram.
    Only the last application writes FP32 masters and rounded producer outputs.
    """
    batch, rows, cols = x.shape
    h, d = sorted((rows, cols))
    tall = rows > cols
    gram = gram or SymGram(
        rows=h,
        width=d,
        bf16=True,
        tall=tall,
        stages=3,
        single_barrier=True,
        k_step=32 if writer else 64,
    )
    poly = poly or SymGram(rows=h, width=h, bf16=True, poly=True, stages=2)
    apply = apply or BF16Apply(
        down=tall, hidden=h, width=d, columns=2, stages=3, single_barrier=True
    )
    final = writer or BF16Apply(
        down=tall,
        hidden=h,
        width=d,
        columns=2,
        stages=3,
        single_barrier=True,
        publish_unroll=8,
        collect_peaks=False,
    )
    if not normalized:
        normalize(x)
    src = x.view(torch.int32)
    # Only Z and the last wide direction have to survive across segments.
    # Keep publication whole so the peak and both payload strides stay unchanged.
    size = min(segment or batch, batch)
    z = x.new_empty((batch, h, h // 2), dtype=torch.int32)
    g = torch.empty_like(z[:size])
    dst = torch.empty_like(src if steps % 2 == 0 else src[:size])
    for offset in range(0, batch, size):
        wide = src[offset : offset + size]
        n = len(wide)
        tmp = dst[offset : offset + n] if steps % 2 == 0 else dst[:n]
        square = z[offset : offset + n]
        for i in range(steps):
            launch(gram, n, 1, wide, g[:n])
            launch(poly, n, 1, g[:n], square)
            if i + 1 < steps:
                a, b = (wide, square) if tall else (square, wide)
                launch(apply, n, 1, a, b, tmp)
                wide, tmp = tmp, wide
    last = src if steps % 2 else dst
    a, b = (last, z) if tall else (z, last)
    launch(
        final,
        batch,
        1,
        a,
        b,
        master,
        out,
        x.new_empty(0) if peaks is None else peaks,
        rates,
    )


def _shape(p, slot):
    return getattr(slot, "head_rows", None) or p.size(-2) // (
        2 if slot.split else 1
    ), p.size(-1)


def _scale(group, rows, cols):
    if group["adjust_lr_fn"] == "match_rms_adamw":
        return 0.2 * math.sqrt(max(rows, cols))
    return math.sqrt(max(1, rows / cols))


def controls(opt):
    group = opt.param_groups[0]
    lr = group["lr"]
    sizes = sorted({_shape(p, s) for p, s in opt._slots.items()})
    data = [[1.0, 0.0, 0.0, 0.0]]
    for rows, cols in sizes:
        data.append(
            [1 - lr * group["weight_decay"], -lr * _scale(group, rows, cols), 0.0, 0.0]
        )
    return torch.tensor(data, dtype=torch.float32, pin_memory=True).to(
        opt._device, non_blocking=True
    )


def _moment(opt, p, out, clip):
    state = opt.state[p]
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(opt._slots[p].master)
    launch(FullMomentum(), p.numel(), 1, state["momentum_buffer"], p.grad, clip, out)


def dense_solve(a, steps, plan):
    if plan is not None:
        gram, poly = torch.empty_like(a), torch.empty_like(a)
    for _ in range(steps):
        if plan is None:
            gram = torch.bmm(a, a.mT)
            poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        else:
            launch(plan[0], len(a), 1, a.view(torch.int32), gram.view(torch.int32))
            launch(plan[1], len(a), 1, gram.view(torch.int32), poly.view(torch.int32))
        a = torch.baddbmm(a, poly, a, beta=3.4445)
    return a


def _dense(opt, group, params, rows, cols, rate, clip, outputs):
    # Batch only products. The leading dimension can change the reduction
    # tree, so normalize each original parameter independently.
    x = params[0].new_empty((len(params), *params[0].shape))
    for p, dst in zip(params, x.unbind(), strict=True):
        _moment(opt, p, dst, clip)
    a = x.view(-1, rows, cols)
    if rows > cols:
        a = a.mT
    norms = torch.cat(
        [
            part.norm(dim=(1, 2), keepdim=True)
            for part in a.split(params[0].size(0) // rows)
        ]
    )
    a = a / norms.clamp_min_(1e-7)
    plan = (
        getattr(opt, "_square_plans", {}).get((len(a), rows)) if rows == cols else None
    )
    a = dense_solve(a, group["ns_steps"], plan)
    delta = (a.mT if rows > cols else a).contiguous().view_as(x)
    for p, direction in zip(params, delta.unbind(), strict=True):
        launch(
            FullPublish(False),
            p.numel(),
            1,
            opt._slots[p].master,
            direction,
            outputs[p],
            x.new_empty(0),
            rate,
        )


def update(opt, control=None, *, dynamic=False):
    """Prepare dense groups once, then stream expert banks one at a time."""
    group = opt.param_groups[0]
    if group["momentum"] != 0.95 or not group["nesterov"]:
        return {}, {}
    if control is None:
        control = controls(opt)
    clip = getattr(opt, "_clip", control[0])
    rates = {
        k: control[i, :2]
        for i, k in enumerate(sorted({_shape(p, s) for p, s in opt._slots.items()}), 1)
    }
    dense = defaultdict(list)
    banks = {}
    outputs = {}
    for p, s in opt._slots.items():
        if (
            p.grad is None
            or p.grad.dtype != torch.bfloat16
            or not p.grad.is_contiguous()
            or p.grad.data_ptr() % 8
        ):
            continue
        r, c = _shape(p, s)
        if p.ndim == 3:
            if (
                min(r, c) in (128, 256)
                and max(r, c) in (512, 768, 1024)
                and p.numel() // (r * c) <= 65535
            ):
                banks[p] = (clip, rates[r, c])
        elif p.ndim == 2:
            dense[r, c, p.size(0)].append(p)
    for (r, c, _), params in dense.items():
        if len(params) < 2:
            continue
        # Bound temporary space for wide dense MLPs.
        chunk = max(1, min(32, 2**24 // params[0].numel()))
        if (r, c) == (1024, 512):
            chunk = 1
        for i in range(0, len(params), chunk):
            part = params[i : i + chunk]
            for p in part:
                outputs[p] = p if dynamic else torch.empty_like(p.grad)
            _dense(opt, group, part, r, c, rates[r, c], clip, outputs)
    return outputs, banks


def bank(opt, p, inputs, *, out=None):
    clip, rates = inputs
    s = opt._slots[p]
    x = torch.empty_like(p.grad)
    _moment(opt, p, x, clip)
    if out is None:
        out = torch.empty_like(x)
    symmetric(
        x.view(-1, *_shape(p, s)),
        s.master,
        out,
        rates,
        opt.param_groups[0]["ns_steps"],
        gram=getattr(opt, "_gram_plans", {}).get(p),
    )
    return out


def _variants(rows, cols, delayed):
    h, d = sorted((rows, cols))
    from dataclasses import replace

    base = SymGram(
        rows=h,
        width=d,
        bf16=True,
        tall=rows > cols,
        stages=3,
        single_barrier=True,
        k_step=32 if delayed else 64,
    )
    other = replace(base, k_step=96 - base.k_step)
    return (
        base,
        other,
        replace(other, stages=4),
        replace(base, stages=4),
        replace(other, warps=2),
        replace(base, warps=2),
    )


@torch.no_grad()
def tune(opt, search):
    """Select Gram kernels, dense square products and captured publication schedules."""
    from ._tuning import choose_gram

    group = opt.param_groups[0]
    if search.mode == "off" or group["momentum"] != 0.95 or not group["nesterov"]:
        return
    opt._gram_plans = {}
    opt.muon_results.clear()
    records = {}
    delayed = {p: w for p, w in opt._delayed.writers} if opt._delayed else {}
    for p, s in opt._slots.items():
        if p.ndim != 3:
            continue
        r, c = _shape(p, s)
        batch = p.numel() // (r * c)
        if (
            min(r, c) not in (128, 256)
            or max(r, c) not in (512, 768, 1024)
            or batch > 65535
        ):
            continue
        options = _variants(r, c, p in delayed)
        key = (batch, r, c, p in delayed)
        if key not in records:
            records[key] = choose_gram(search, s.master.view(batch, r, c), options)
        record = records[key]
        if record:
            opt.gram_results[s.name] = record
            opt._gram_plans[p] = options[record["winner"]]
            if p in delayed:
                delayed[p].gram = opt._gram_plans[p]

    from ._muon_schedule import tune_banks, tune_squares

    tune_banks(opt, search)
    tune_squares(opt, search)
