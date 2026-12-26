"""Experimental shared input path for frozen SiTU experts, outside default dispatch."""

import torch
from torch import Tensor

from ._frozen_situ import ForwardPlan, _check_inputs
from ._short_bank import MAX_SHORT_SLOTS, SHORT_GATES, short_input
from .experimental_situ_eden import _aligned, _alloc, _check_buffers, _prepare
from .experimental_situ_moe import _capacity, _layout, _pad, _scatter


@torch.library.custom_op(
    "rtx_experimental::frozen_bank_peaks", mutates_args=(), device_types="cuda"
)
def _bank_peaks(
    x: Tensor, banks: list[Tensor], compiled: bool
) -> tuple[Tensor, Tensor]:
    from .kernels.frozen_situ import BankPeaks
    from .kernels.mxfp8_saved import launch

    m, d = x.shape
    _aligned(m, d)
    if len(banks) < 2:
        raise ValueError("Expected routed and shared bank factors")
    _check_buffers(
        x.device,
        [x, *banks],
        [(x.shape, torch.bfloat16)] + [((2,), torch.float32)] * len(banks),
    )
    r, f = _bank_peaks_fake(x, banks, compiled)
    op = BankPeaks(
        d,
        128,
        d,
        0.5,
        compiled,
        x.data_ptr() % 16 == 0,
        fixed_weight_scale=True,
        frozen=True,
    )
    launch(op, m, d, x, r, torch.empty_like(r), f, *banks)
    return r, f


@_bank_peaks.register_fake
def _bank_peaks_fake(x, banks, compiled):
    return x.new_empty(x.shape[0], dtype=torch.float32), x.new_empty(
        (len(banks), 4), dtype=torch.float32
    )


@torch.library.custom_op(
    "rtx_experimental::frozen_native_gather", mutates_args=(), device_types="cuda"
)
def _native_gather(
    q: Tensor, s: Tensor, r: Tensor, ids: Tensor, inv: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.nvfp4_moe import Gather

    n, d, e, c, k, cs = _layout(ids, inv, q.shape[1] * 2)
    # The final partial tile has swizzled scales throughout all 128 rows.
    # Read only live tokens, but retain its complete physical allocation.
    m = (n + 127) // 128 * 128
    _aligned(m, d)
    _check_buffers(
        ids.device,
        [q, s, r],
        [
            ((m, d // 2), torch.uint8),
            ((m, d // 16), torch.float8_e4m3fn),
            ((m,), torch.float32),
        ],
    )
    if q.data_ptr() % 8:
        raise ValueError("Expected aligned SiTU token bytes")
    out = _native_gather_fake(q, s, r, ids, inv)
    launch(
        Gather(n, c, e, k, equalize=True, native_input=True),
        cs,
        d,
        q,
        s,
        ids,
        inv,
        *out[:2],
        r,
        *out[2:],
    )
    return out


@_native_gather.register_fake
def _native_gather_fake(q, s, r, ids, inv):
    rows = ids.shape[0] * _capacity(ids)
    return (*_alloc(q, rows, q.shape[1] * 2), r.new_empty(rows))


def shared_input(model, x, ids, v, inv, route, dense):
    """Compute equalizers once, then consume one native pack in all dense banks.

    Gather reads that same pack. Direct scatter instead encodes and distributes
    routes from X in one launch, sharing only the equalizers and global peak.
    """
    if torch.is_grad_enabled() or model.training or not model.shared:
        raise RuntimeError("Expected a frozen SiTU mixture with a shared bank")
    bank = model.routed
    _check_inputs(x, ids, v, inv, bank.e, bank.d, bank.outer.device, bank.h)
    if route.panel != bank.panel or route.grouped_scales and not route.scatter:
        raise ValueError("Invalid frozen bank layout")
    if route.gate.startswith("inline_"):
        # The inline schedule consumes BF16 directly. Compare it against
        # a routed consumer of the shared native pack in the reuse trial.
        route = ForwardPlan("short_wide" if ids.shape[1] <= MAX_SHORT_SLOTS else "tma")
    n = x.shape[0]
    if route.scatter and (ids.numel() != inv.numel() or ids.shape[1] % 128 or n % 128):
        raise ValueError("Scatter requires full balanced slots")
    banks = [bank.outer, *(s.outer for s in model.shared)]
    if route.gate == "short_direct":
        q, s, r, f = short_input(x, banks, torch.compiler.is_compiling())
    else:
        padded = _pad(x)
        r, f = _bank_peaks(padded, banks, torch.compiler.is_compiling())
        q, s = _prepare(padded, [f[0, :1], r], "linear_native_row")
    if route.gate in SHORT_GATES:
        out = bank._short(q, s, r, f[0], ids, v, inv, route)
    else:
        if route.scatter:
            a, sa, rows, _ = _scatter(padded, f[0, :1], r, inv, route.grouped_scales)
        else:
            a, sa, rows = _native_gather(q, s, r, ids, inv)
        out = bank._project(a, sa, rows, f[0], ids, v, inv, route.gate)
    for i, shared in enumerate(model.shared):
        extra = shared._project(q, s, r, f[i + 1], dense.gate, dense.tile, dense.k128)
        out = out + extra[:n].float()
    return out.bfloat16()
