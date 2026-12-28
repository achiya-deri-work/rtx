"""Optional H128/H256 expert projection using half of a 128-channel weight panel."""

import torch

from .experimental_situ_eden import _aligned, _check_buffers
from .experimental_situ_moe import _layout, _panel_project_fake
from .fp4 import _check_sm12x, _packed_fp4_view


@torch.library.custom_op(
    "rtx_experimental::situ_half_panel", mutates_args=(), device_types="cuda"
)
def half_panel(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    factors: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    inverse: torch.Tensor,
    panel: int,
    k128: bool,
    combine: bool,
    wide_down: bool = False,
) -> torch.Tensor:
    """The weight ABI is still 128 channels. Only the BF16 scratch is narrower."""
    return _half_panel(
        a, b, sa, sb, factors, ids, weights, inverse, panel, k128, combine, wide_down
    )


def _half_panel(
    a, b, sa, sb, factors, ids, weights, inverse, panel, k128, combine, wide_down,
    *, shared=None, residual=None,
):
    _check_sm12x(a.device)
    if (
        panel != 128
        or a.ndim != 2
        or ids.ndim != 2
        or b.ndim != 2
        or ids.shape[0] == 0
        or (wide_down and not combine)
        or (shared is not None and not combine)
    ):
        raise ValueError("Expected native 128-channel expert weight panels")
    _, d, e, c, k, cs = _layout(ids, inverse, b.shape[0] // ids.shape[0])
    if a.device != ids.device or k > 16:
        raise ValueError("Expected <=16 routes on the same GPU")
    h = 2 * a.size(1)
    if h not in ((128, 256) if combine else (256, 512)):
        raise ValueError("Expected H128 or H256 expert panels")
    _aligned(e * cs, h)
    _aligned(e * d, h)
    sf = torch.float8_e4m3fn
    _check_buffers(
        a.device,
        [a, b, sa, sb, factors, weights],
        [
            ((e * cs, h // 2), torch.uint8),
            ((e * d, h // 2), torch.uint8),
            ((e * cs, h // 16), sf),
            ((e * d, h // 16), sf),
            ((2 if combine else e * cs,), torch.float32),
            ((e, c), torch.float32),
        ],
    )
    if any(x.data_ptr() % 16 for x in (a, b, sa, sb)):
        raise ValueError("Expected aligned expert operands")
    with torch.cuda.device(a.device):
        result = torch.empty_like(shared) if shared is not None else _panel_project_fake(
            a, b, sa, sb, factors, ids, weights, inverse, panel, k128, combine
        )
        scratch = a.new_empty((e * cs, 64), dtype=torch.bfloat16)
        launch = _prepare(
            (a, b, sa, sb, factors, ids, weights, inverse),
            scratch,
            result,
            wide_down or not combine or h == 256,
            4,
            16,
            128 if h == 128 or k128 else 256,
            shared=shared,
            residual=residual,
        )
        launch()
        return result


half_panel.register_fake(_panel_project_fake)


def _prepare(data, scratch, y, wide, vector, lanes, tile, *, shared=None, residual=None):
    from .kernels.mxfp8_moe_token_reduce import compile_panel_reduce
    from .kernels.situ_half_panel import compile_half_panel

    a, b, sa, sb, factors, ids, weights, inverse = data
    e, c = ids.shape
    n, r = inverse.shape
    cs = scratch.shape[0] // e
    k = a.shape[1] * 2
    combine = y.dtype == torch.float32 or shared is not None
    d = b.shape[0] // e
    if shared is not None or residual is not None:
        if shared is None or residual is None:
            raise ValueError("Expected both shared output and residual")
        _check_buffers(a.device, [shared, residual, y], [((n, d), torch.bfloat16)] * 3)
        if any(t.data_ptr() % (2 * vector) for t in (shared, residual, y)):
            raise ValueError("Expected aligned token matrices")
    reduce = compile_panel_reduce(
        n, 64, e, c, r, cs, d, combine, vector=vector, lanes=lanes,
        add_shared=shared is not None, add_residual=residual is not None,
    )
    gemms = [compile_half_panel(e, cs, k, h, wide, tile, combine=combine) for h in range(2)]
    aq, bq = _packed_fp4_view(a), _packed_fp4_view(b).view(d // 128, e * 128, k // 2)
    ax = sa.view(e * cs // 128, k // 128, 1024)
    bx = sb.view(d // 128, e, k // 128, 1024)

    def run():
        for j in range(d // 128):
            for h, gemm in enumerate(gemms):
                start = j * 128 + h * 64
                gemm(aq, bq[j], ax, bx[j], scratch, factors)
                reduce(
                    scratch,
                    ids,
                    inverse,
                    weights,
                    scratch if shared is None else shared.narrow(1, start, 64),
                    y.narrow(1, start, 64),
                    weights if residual is None else residual.narrow(1, start, 64),
                )

    return run
