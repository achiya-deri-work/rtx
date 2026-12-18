"""Research kernels for feeding MXFP8 dO directly into the attention backward."""
import torch
import triton
import triton.language as tl

from rtx.kernels.qk_mxfp8_output_backward import _dual_dy, _fused, _weight, store_transpose


# M, N, K, warps, stages, reuse O in the epilogue, dual dY tile M/N.
FUSED_TILES = (
    (64, 128, 64, 4, 3, True, 64, 128),
    (64, 128, 64, 4, 3, False, 64, 128),
    (64, 128, 64, 4, 4, True, 64, 64),
    (128, 128, 64, 4, 3, False, 64, 64),
    (64, 128, 128, 4, 3, True, 64, 64),
    (64, 128, 128, 4, 2, True, 128, 64),
    (32, 128, 64, 2, 3, True, 32, 128),
    (128, 128, 128, 4, 2, False, 64, 128),
    (64, 128, 128, 4, 3, True, 32, 128),
    (128, 128, 64, 8, 3, True, 64, 128),
    (64, 128, 64, 4, 4, True, 128, 64),
)


def scale_tile(layout):
    return {"mma64": 64, "mma128": 128, "row_major": 0}[layout]


def fused_projection(dy, weight, o, os, rows, dw, cfg, variant, pack):
    t, e = dy.shape
    w = weight.shape[1]
    p = rows.numel()
    d = o.shape[-1]
    if (e % 128 or w % 128 or p % 128 or d not in (64, 128)
            or o.shape != (t, 8, d) or weight.shape != (e, 8*d)
            or not dy.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("expected contiguous 128-aligned study geometry")
    m, n, k, warps, stages, reuse, a, b = FUSED_TILES[variant]
    x = dy.new_empty((p, e), dtype=torch.float8_e4m3fn)
    xs = os.new_empty((p, e // 32))
    wt = x.new_empty((w, e))
    ws = os.new_empty((w, e // 32))
    _dual_dy[(p // a, e // b)](dy, rows, x, xs, dw.quantized_a, dw.scales_a.view(torch.uint8),
                                p, e, scale_tile(cfg.quant_a.scale_layout), a, b, num_warps=4)
    _weight[(e // 64, w // 64)](weight, wt, ws, e, w, 64, 64, num_warps=4)
    layout = cfg.resolved_quant_b().scale_layout
    if not reuse:
        pack(o.view(torch.float8_e4m3fn), os, rows, dw.quantized_b, dw.scales_b, layout, False)
    state = (torch.empty_like(o, dtype=torch.float8_e4m3fn), torch.empty_like(os),
             o.new_empty((8, t), dtype=torch.float32), torch.empty_like(o, dtype=torch.float32))
    _fused[(p // m, w // n)](x, xs, wt, ws, rows, o, os, *state,
                              dw.quantized_b if reuse else None,
                              dw.scales_b.view(torch.uint8) if reuse else None,
                              t, p, e, w, d, scale_tile(layout), m, n, k,
                              num_warps=warps, num_stages=stages)
    grad = torch.empty_like(weight)
    dw.matmul(grad)
    return state, grad
