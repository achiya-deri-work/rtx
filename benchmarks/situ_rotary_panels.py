"""Schedule whole 512-token sequences through QKV, normalization and RoPE."""

import torch
from torch import Tensor

from rtx import experimental_direct_projection as direct
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_projection import PairPack
from rtx.kernels.mxfp8_saved import launch

from . import tail_fast_rope as rope


@torch.library.custom_op(
    "rtx_experimental::study_rotary_panels", mutates_args=(), device_types="cuda"
)
def panels(
    x: Tensor,
    w: Tensor,
    norm: Tensor,
    c: Tensor,
    s: Tensor,
    rows: int,
    tile: str,
    order: str,
    neighbors: bool = False,
) -> tuple[Tensor, Tensor]:
    _check_sm12x(x.device)
    m, d = x.shape
    n = 3 * d
    if (
        d != 768
        or m not in (32768, 65536)
        or rows <= 0
        or rows % 512
        or m % rows
        or order not in ("backward_order", "pack_once", "stream")
        or (neighbors and order != "stream")
        or tile not in ("plain", "k256", "k256_full_n", "k256_split")
        or (tile == "k256_split" and (order != "backward_order" or m != 65536))
    ):
        raise ValueError(
            "Expected D768 whole 512-token sequences and a valid QKV schedule"
        )
    direct._check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
    )
    with torch.cuda.device(x.device):
        x, w = (v if v.data_ptr() % 16 == 0 else v.clone() for v in (x, w))
        if order == "backward_order":
            proj = direct._direct_forward(x, w, tile).view(-1, 512, n)
            qk = rope.fake_f(proj, norm, c, s)
        else:
            proj, qk = fake(x, w, norm, c, s, rows, tile, order)
        _, seq, heads = rope.check(proj, norm, c, s, 1)
        op = rope.Rotary(heads, seq, 1, False, m * d)
        empty = x.new_empty(4)

        def consume(start):
            # Positions start at zero in every panel, each contains whole sequences.
            launch(
                op,
                rows * heads,
                64,
                proj.view(m, n)[start : start + rows],
                norm,
                c,
                s,
                empty,
                empty,
                empty,
                qk.view(-1)[start * d :],
                c,
            )

        if order == "backward_order":
            for start in reversed(range(0, m, rows)):
                consume(start)
            return proj, qk

        if neighbors:
            from .situ_neighbors import NeighborPack

            pack = NeighborPack(d, True)
        else:
            pack = PairPack(d, True)
        qx, ax = direct._alloc(x, m if order == "pack_once" else rows, d)
        qw, aw = direct._alloc(w, n, d)
        f = x.new_empty(2, dtype=torch.float32)
        if order == "pack_once":
            launch(pack, m, n, x, w, f, qx, ax, qw, aw)
        for start in range(0, m, rows):
            sl = slice(start, start + rows)
            if order == "pack_once":
                values, scales = qx[sl], ax[sl]
            else:
                launch(pack, rows, n if not start else 0, x[sl], w, f, qx, ax, qw, aw)
                values, scales = qx, ax
            direct._prepared(values, qw, scales, aw, f, tile, proj.view(m, n)[sl])()
            consume(start)
        return proj, qk


@panels.register_fake
def fake(x, w, norm, c, s, rows, tile, order, neighbors=False):
    proj = x.new_empty((x.shape[0] // 512, 512, w.shape[0]))
    return proj, rope.fake_f(proj, norm, c, s)


def mx_schedule(m, tile):
    from .tail_thorough import mx_linear

    return mx_linear(
        {"idx": 1, "f": tile, "dx": "n2", "dw": "n2", "stream": "dual_stream"},
        m,
        2304,
        768,
    )[0]


def mx_panels(x, w, norm, c, s, rows, tile, order, runners):
    """Benchmark-only counterpart, with the identical QK plane layout."""
    from rtx import fp8

    m, d = x.shape
    cfg = mx_schedule(m, tile)
    assert cfg.quant_launches == "dual" and cfg.quant.scale_layout == "mma128"
    h = m if order != "stream" else rows
    # Keep persistent operand storage live across replay, outside graph pools.
    if runners is None:
        # Short-lived storage belongs to this call or its graph, never a global cache.
        runner = fp8._PrequantRunner(
            "dual",
            fp8.compile_mxfp8_dual_quant(
                h,
                3 * d,
                d,
                cfg.quant,
                weight_scale_layout="mma128",
                source_alignment=16,
            ),
            None,
            fp8.compile_mxfp8_gemm(fp8.MXFP8Problem(h, 3 * d, d), cfg.gemm),
            x.new_empty((h, d), dtype=torch.float8_e4m3fn),
            w.new_empty(w.shape, dtype=torch.float8_e4m3fn),
            fp8._allocate_scales(h, d, "mma128", x.device),
            fp8._allocate_scales(3 * d, d, "mma128", x.device),
            None,
        )
    elif (h, tile) not in runners:
        runners[h, tile] = fp8._build_prequant_runner(
            x[:h], w, fp8._intern_prequant_config(cfg)
        )
    if runners is not None:
        runner = runners[h, tile]
    raw, qk = fake(x, w, norm, c, s, rows, tile, order)
    rope.check(raw, norm, c, s, 1)
    y = raw.view(m, 3 * d)
    op = rope.Rotary(12, 512, 1, False, m * d)
    empty = x.new_empty(4)

    def consume(start):
        launch(
            op,
            rows * 12,
            64,
            y[start : start + rows],
            norm,
            c,
            s,
            empty,
            empty,
            empty,
            qk.view(-1)[start * d :],
            c,
        )

    if order == "backward_order":
        runner(x, w, y)
        for start in reversed(range(0, m, rows)):
            consume(start)
        return raw, qk
    gemm = fp8.compile_mxfp8_gemm(fp8.MXFP8Problem(rows, 3 * d, d), cfg.gemm)
    qx, qw, sx, sw = runner.qx, runner.qw, runner.sx, runner.sw
    runner.quant_x(x[:h], w, qx, qw, sx, sw)
    if order == "stream":
        quant = fp8.compile_mxfp8_quant(rows, d, cfg.quant, source_alignment=16)
    for start in range(0, m, rows):
        if order == "stream" and start:
            quant(x[start : start + rows], qx, sx)
        off = start if order == "pack_once" else 0
        gemm(
            qx[off : off + rows],
            qw,
            sx[off // 128 : (off + rows) // 128],
            sw,
            y[start : start + rows],
        )
        consume(start)
    return raw, qk


@torch.library.custom_op(
    "rtx_experimental::study_mx_rotary_panels", mutates_args=(), device_types="cuda"
)
def mx_stream(
    x: Tensor, w: Tensor, norm: Tensor, c: Tensor, s: Tensor, rows: int, tile: str
) -> tuple[Tensor, Tensor]:
    _check_sm12x(x.device)
    m, d = x.shape
    if (
        m not in (32768, 65536)
        or d != 768
        or rows not in (8192, 16384)
        or tile not in ("n1", "n2", "n4")
    ):
        raise ValueError("Expected D768 and a measured MXFP8 projection tile")
    direct._check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((3 * d, d), torch.bfloat16)]
    )
    with torch.cuda.device(x.device):
        x, w = (v if v.data_ptr() % 16 == 0 else v.clone() for v in (x, w))
        return mx_panels(x, w, norm, c, s, rows, tile, "stream", None)


@mx_stream.register_fake
def mx_fake(x, w, norm, c, s, rows, tile):
    return fake(x, w, norm, c, s, rows, tile, "stream")


class MXPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, norm, c, s, plan, key):
        from rtx.fp8_bwd import _intern_bwd_config

        ctx.key = _intern_bwd_config(key)
        raw, qk = mx_stream(x, w, norm, c, s, *plan)
        ctx.save_for_backward(raw, norm, c, s, x, w)
        q, k = qk.unbind(0)
        return q, k, raw.view(-1, 512, 3, 12, 64)[:, :, 2]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, q, k, v):
        from rtx.fp8_bwd import _mxfp8_bwd_compiler_visible

        raw, norm, c, s, x, w = ctx.saved_tensors
        grad, part = rope.backward(
            raw, norm, c, s, q.contiguous(), k.contiguous(), v.contiguous(), 8
        )
        dx, dw = _mxfp8_bwd_compiler_visible(grad.flatten(0, 1), x, w, ctx.key)
        return dx, dw, part.sum(0).to(norm.dtype), None, None, None, None
