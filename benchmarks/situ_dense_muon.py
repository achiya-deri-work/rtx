"""Batch independent dense Muon updates across identical decoder blocks."""

import math
from collections import defaultdict
from functools import partial
from unittest.mock import patch

import torch

from rtx.kernels.expert_muon import FullMomentum, FullPublish
from rtx.kernels.mxfp8_saved import launch

from .g2detr_grouped_muon import _batched_zeropower


def replay_batched_norms():
    """Reproduce the pre-fix history only for frozen studies and diagnostics."""
    return patch(f"{__name__}.grouped", partial(grouped, independent_norms=False))


def rate_table(plan):
    """Use the logical matrix shape for the reference AdamW-matched multiplier."""
    table = {}
    for rows, parts in plan:
        base = parts[0][0]
        size = max(rows, base.shape[1])
        if size not in table:
            table[size] = base.new_tensor(
                [1 - 3e-5, -3e-4 * 0.2 * math.sqrt(size)], dtype=torch.float32
            )
    return table


def groups(entries, width, *, expanded=False):
    hidden = width * 5 // 2 if expanded else 512
    if expanded and width not in (512, 1024):
        raise ValueError("Expected a qualified dense width")
    result = defaultdict(list)
    for p, master, buf, rows in entries:
        if (
            p.ndim != 2
            or p.dtype != torch.bfloat16
            or not p.is_contiguous()
            or rows <= 0
            or p.shape[0] % rows
            or width not in (512, 768, 1024)
            or (p.shape[0], p.shape[1], rows)
            not in {
                (3 * width, width, 64),
                (width, width, width),
                (2 * hidden, width, hidden),
                (width, hidden, width),
            }
            or p.numel() % 1024
            or any(
                t.dtype != torch.float32
                or t.shape != p.shape
                or not t.is_contiguous()
                or t.device != p.device
                for t in (master, buf)
            )
        ):
            raise ValueError("Expected BF16 projections with aligned FP32 state")
        result[(p.device, *p.shape, rows)].append((p, master, buf))
    plan = []
    for (_, height, cols, rows), parts in result.items():
        # A batched tall 1024 x 512 solve changes the rounding of the Torch
        # reference. Keep its single-matrix calls, including for the fused path.
        if (rows, cols) == (1024, 512):
            plan.extend((rows, [part]) for part in parts)
        else:
            plan.append((rows, parts))
    return tuple(plan)


def reference(entries, clip):
    for p, m, buf, rows in entries:
        grad = p.grad.float() * clip
        buf.lerp_(grad, 0.05)
        look = grad.lerp(buf, 0.95).view(-1, rows, p.shape[1])
        delta = _batched_zeropower(look, (3.4445, -4.775, 2.0315), 5, 1e-7)
        rate = -3e-4 * 0.2 * math.sqrt(max(rows, p.shape[1]))
        m.mul_(1 - 3e-5).add_(delta.reshape_as(m), alpha=rate)
        p.copy_(m)


def grouped(plan, clip, rates, *, fused=True, independent_norms=True):
    for rows, parts in plan:
        base = parts[0][0]
        cols = base.shape[1]
        size = max(rows, cols)
        if isinstance(rates, dict):
            pair = rates[size]
        else:
            if fused and size > 1024:
                raise ValueError("Expanded SiTU requires per-shape Muon rates")
            pair = rates
        x = base.new_empty((len(parts), *base.shape))
        for (p, _, buf), dst in zip(parts, x.unbind(), strict=True):
            if not p.grad.is_contiguous() or p.grad.data_ptr() % 8:
                raise ValueError("Expected aligned dense gradients")
            if fused:
                launch(FullMomentum(), p.numel(), 1, buf, p.grad, clip, dst)
            else:
                grad = p.grad.float() * clip
                buf.lerp_(grad, 0.05)
                dst.copy_(grad.lerp(buf, 0.95))
        delta = _batched_zeropower(
            x.view(-1, rows, cols),
            (3.4445, -4.775, 2.0315),
            5,
            1e-7,
            norm_batch=base.shape[0] // rows if independent_norms else None,
        )
        if fused:
            delta = delta.contiguous()
        for (p, master, _), step in zip(
            parts, delta.reshape_as(x).unbind(), strict=True
        ):
            if fused:
                launch(
                    FullPublish(False),
                    p.numel(),
                    1,
                    master,
                    step,
                    p,
                    p.new_empty(0),
                    pair,
                )
            else:
                rate = -3e-4 * 0.2 * math.sqrt(max(rows, cols))
                master.mul_(1 - 3e-5).add_(step, alpha=rate)
                p.copy_(master)
