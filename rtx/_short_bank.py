"""Frozen H128 projection schedules for 16-row stripes per expert."""

import torch
from torch import Tensor

from .experimental_situ_eden import _aligned, _alloc, _check_buffers
from .experimental_situ_moe import _layout
from .fp4 import _check_sm12x

SHORT_GATES = ("short_wide", "short", "short_direct")
MAX_DIRECT_ROWS = 512
MAX_SHORT_SLOTS = 48


@torch.library.custom_op(
    "rtx_experimental::situ_short_input", mutates_args=(), device_types="cuda"
)
def short_input(
    x: Tensor, banks: list[Tensor], compiled: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pack live BF16 rows, producing explicit zeros only in the packed layout."""
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import Peaks
    from .kernels.situ_short_input import ShortInput

    _check_sm12x(x.device)
    n, d = x.shape
    if not banks or not 0 < n <= MAX_DIRECT_ROWS or d > 1024:
        raise ValueError("Expected short frozen input with at least one weight bank")
    m = (n + 127) // 128 * 128
    _aligned(m, d)
    _check_buffers(
        x.device,
        [x, *banks],
        [(x.shape, torch.bfloat16)] + [((2,), torch.float32)] * len(banks),
    )
    q, s, r, f = short_input_fake(x, banks, compiled)
    peaks = Peaks(
        d,
        128,
        d,
        0.5,
        compiled,
        x.data_ptr() % 16 == 0,
        fixed_weight_scale=True,
        frozen=True,
    )
    launch(ShortInput(peaks, m), n, d, x, r, torch.empty_like(r), q, s, f, *banks)
    return q, s, r, f


@short_input.register_fake
def short_input_fake(x, banks, compiled):
    n, d = x.shape
    m = (n + 127) // 128 * 128
    return (
        *_alloc(x, m, d),
        x.new_empty(m, dtype=torch.float32),
        x.new_empty((len(banks), 4), dtype=torch.float32),
    )


@torch.library.custom_op(
    "rtx_experimental::situ_short_bank", mutates_args=(), device_types="cuda"
)
def short_bank(
    q: Tensor,
    s: Tensor,
    r: Tensor,
    f: Tensor,
    gu: Tensor,
    sg: Tensor,
    b: Tensor,
    sb: Tensor,
    ids: Tensor,
    v: Tensor,
    inv: Tensor,
    wide: bool,
    single_warp: bool = False,
) -> Tensor:
    from .kernels.mxfp8_moe_token_reduce import compile_token_reduce
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_short_bank import Short

    d = q.shape[1] * 2
    n, _, e, c, k, _ = _layout(ids, inv, d)
    _check_sm12x(q.device)
    m = (n + 127) // 128 * 128
    _aligned(m, d)
    if (
        c > MAX_SHORT_SLOTS
        or d > 1024
        or k > 8
        or e * 256 * d >= 2**31
        or ids.device != q.device
    ):
        raise ValueError("Expected H128 short frozen experts")
    sf = torch.float8_e4m3fn
    _check_buffers(
        q.device,
        [q, s, r, f, gu, sg, b, sb, v],
        [
            ((m, d // 2), torch.uint8),
            ((m, d // 16), sf),
            ((m,), torch.float32),
            ((4,), torch.float32),
            ((e * 256, d // 2), torch.uint8),
            ((e * 256, d // 16), sf),
            ((e * d, 64), torch.uint8),
            ((e * d, 8), sf),
            ((e, c), torch.float32),
        ],
    )
    if any(a.data_ptr() % 4 for a in (q, s, gu, sg, b, sb)):
        raise ValueError("Expected word-aligned frozen operands")
    z, sz = _alloc(q, e * 128, 128)
    stride = (c + 15) // 16 * 16
    tmp = q.new_empty((e * stride, d), dtype=torch.bfloat16)
    out = short_fake(q, s, r, f, gu, sg, b, sb, ids, v, inv, wide)
    # The direct pack pairs with single-warp gate blocks. The wide control
    # spans two experts for one stripe and one expert for larger pools.
    wide_warps = 1 if single_warp else (8 if c <= 16 else 4)
    gate = Short(d, True, 8, wide_warps if wide else 2, c, k, n, d // 64 if wide else 2)
    down = Short(d, False, 4, 4, slots=stride if stride > 16 else 0)
    launch(gate, e, 256, q, gu, s, sg, f, r, z, sz, ids, inv)
    launch(down, e, d, z, b, sz, sb, f[2:], r, tmp, sz, ids, inv)
    with torch.cuda.device(q.device):
        compile_token_reduce(n, d, e, c, k, 128, "combine", stride)(
            tmp, ids, inv, v, tmp, out, v
        )
    return out


@short_bank.register_fake
def short_fake(q, s, r, f, gu, sg, b, sb, ids, v, inv, wide, single_warp=False):
    return q.new_empty((inv.shape[0], q.shape[1] * 2), dtype=torch.float32)
