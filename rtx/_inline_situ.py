"""Opt-in on-chip activation packing for small frozen H128 expert pools."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from .experimental_situ_eden import _check_buffers
from .experimental_situ_moe import _layout
from .fp4 import _check_sm12x


@dataclass(frozen=True)
class InlineSchedule:
    rows: int
    tile_k: int
    warps: int
    stages: int

    @property
    def name(self):
        return f"inline_{self.rows}_{self.tile_k}_{self.warps}_{self.stages}"

    def supports(self, d, c):
        return (
            self.rows in (16, 32)
            and (self.rows == 16 or c > 16)
            and self.warps in (8, 16)
            and self.tile_k in (64, 128, 256, 512)
            and d % self.tile_k == 0
            and 1 <= self.stages <= min(3, d // self.tile_k)
        )


@lru_cache(maxsize=192)
def schedules(d, c, *, shortlist=False):
    """Keep the measured front runners early in a bounded first-hit search."""
    if d not in (512, 768, 1024) or not 1 <= c <= 64:
        return ()
    first = [
        InlineSchedule(16, 256, 16, 2),
        InlineSchedule(16, 256, 16, 1),
        InlineSchedule(16, 512, 16, 1),
        InlineSchedule(32, 256, 16, 3),
        InlineSchedule(32, 256, 16, 2),
        InlineSchedule(16, 256, 16, 3),
        InlineSchedule(16, 128, 16, 3),
        InlineSchedule(16, 128, 8, 2),
    ]
    if shortlist:
        return tuple(p for p in first if p.supports(d, c))
    all_configs = [
        InlineSchedule(m, k, w, s)
        for k in (256, 128, 512, 64)
        for m in (16, 32)
        for w in (16, 8)
        for s in (2, 1, 3)
    ]
    return tuple(dict.fromkeys(p for p in first + all_configs if p.supports(d, c)))


def _validate(x, ids, v, inv, gu, sg, down, sd, factors, plan):
    _check_sm12x(x.device)
    n, d, e, c, k, _ = _layout(ids, inv, x.shape[1])
    cfg = next((p for p in schedules(d, c) if p.name == plan), None)
    if (
        cfg is None
        or k > 8
        or n * k > e * c
        or ids.device != x.device
        or (n > 512 and n % 128)
        or e * 256 * d >= 2**31
    ):
        raise ValueError("Unsupported inline H128 schedule or geometry")
    sf = torch.float8_e4m3fn
    _check_buffers(
        x.device,
        [x, v, gu, sg, down, sd, factors],
        [
            ((n, d), torch.bfloat16),
            ((e, c), torch.float32),
            ((e * 256, d // 2), torch.uint8),
            ((e * 256, d // 16), sf),
            ((e * d, 64), torch.uint8),
            ((e * d, 8), sf),
            ((2,), torch.float32),
        ],
    )
    if any(a.data_ptr() % 4 for a in (gu, sg, down, sd)):
        raise ValueError("Unaligned inline H128 input")
    return n, d, e, c, k, cfg


@torch.library.custom_op(
    "rtx_experimental::situ_inline_bank", mutates_args=(), device_types="cuda"
)
def inline_bank(
    x: Tensor,
    ids: Tensor,
    v: Tensor,
    inv: Tensor,
    gu: Tensor,
    sg: Tensor,
    down: Tensor,
    sd: Tensor,
    factors: Tensor,
    plan: str,
    compiled: bool,
) -> Tensor:
    from ._frozen_situ import _input_factors
    from .kernels.mxfp8_moe_token_reduce import compile_token_reduce
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_inline import InlineSiTU

    n, d, e, c, k, cfg = _validate(x, ids, v, inv, gu, sg, down, sd, factors, plan)
    if x.data_ptr() % 16:
        x = x.clone()
    if n > 512:
        r, partial = _input_factors(x, factors, compiled)
    else:
        r = x.new_empty((n + 127) // 128 * 128, dtype=torch.float32)
        partial = torch.empty_like(r)
    stride = (c + cfg.rows - 1) // cfg.rows * cfg.rows
    tmp = x.new_empty((e * stride, d))
    out = x.new_empty((n, d), dtype=torch.float32)
    op = InlineSiTU(d, n, k, c, compiled, cfg.rows, cfg.tile_k, cfg.warps, cfg.stages)
    launch(op, e, d, x, r, partial, gu, sg, factors, ids, inv, down, sd, tmp)
    with torch.cuda.device(x.device):
        compile_token_reduce(n, d, e, c, k, 128, "combine", stride)(
            tmp, ids, inv, v, tmp, out, v
        )
    return out


@inline_bank.register_fake
def _inline_fake(x, ids, v, inv, gu, sg, down, sd, factors, plan, compiled):
    return x.new_empty(x.shape, dtype=torch.float32)


SHARING = ("pack2", "scan1", "pack1")


@torch.library.custom_op(
    "rtx_experimental::situ_inline_shared", mutates_args=(), device_types="cuda"
)
def inline_shared(
    x: Tensor,
    ids: Tensor,
    v: Tensor,
    inv: Tensor,
    gu: Tensor,
    sg: Tensor,
    down: Tensor,
    sd: Tensor,
    factors: Tensor,
    banks: list[Tensor],
    mode: str,
    compiled: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Expose the exact same native pack and scales to every shared expert."""
    from .kernels.mxfp8_moe_token_reduce import compile_token_reduce
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import Peaks
    from .kernels.situ_inline import SharedPack, SharedScan
    from .kernels.situ_short_input import ShortInput

    if mode not in SHARING or not banks or x.shape[0] > 1024 or x.shape[0] % 128:
        raise ValueError("Expected shared inline plan on 128-aligned pools up to 1024")
    stages = 2 if mode == "pack2" else 1
    n, d, e, c, k, _ = _validate(
        x, ids, v, inv, gu, sg, down, sd, factors, f"inline_16_256_16_{stages}"
    )
    _check_buffers(x.device, banks, [((2,), torch.float32)] * len(banks))
    if x.data_ptr() % 16:
        x = x.clone()
    out, q, s, r, f = _shared_fake(
        x, ids, v, inv, gu, sg, down, sd, factors, banks, mode, compiled
    )
    partial = torch.empty_like(r)
    peaks = Peaks(d, 128, d, 0.5, compiled, True, fixed_weight_scale=True, frozen=True)
    launch(ShortInput(peaks, n), n, d, x, r, partial, q, s, f, factors, *banks)
    stride = (c + 15) // 16 * 16
    tmp = x.new_empty((e * stride, d))
    cls, values = (SharedScan, (x,)) if mode == "scan1" else (SharedPack, (q, s))
    op = cls(d, n, k, c, compiled, 16, 256, 16, stages)
    # Through 512 rows the CTA reduces the scan's partial peaks itself.
    # Larger pools consume the complete outer factor from the pack kernel.
    launch(
        op,
        e,
        d,
        *values,
        r,
        partial if n <= 512 else f[0],
        gu,
        sg,
        factors,
        ids,
        inv,
        down,
        sd,
        tmp,
    )
    with torch.cuda.device(x.device):
        compile_token_reduce(n, d, e, c, k, 128, "combine", stride)(
            tmp, ids, inv, v, tmp, out, v
        )
    return out, q, s, r, f


@inline_shared.register_fake
def _shared_fake(x, ids, v, inv, gu, sg, down, sd, factors, banks, mode, compiled):
    from .experimental_situ_eden import _alloc

    n, d = x.shape
    return (
        x.new_empty(x.shape, dtype=torch.float32),
        *_alloc(x, n, d),
        x.new_empty(n, dtype=torch.float32),
        x.new_empty((1 + len(banks), 4), dtype=torch.float32),
    )
