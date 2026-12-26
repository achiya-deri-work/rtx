"""E32 expert branch schedules. The caller owns both sides' outputs."""

import torch

from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import (
    _check_buffers,
    _gradient_peaks,
    _product,
    _product_fake,
)
from rtx.experimental_situ_moe import _reduce, _reduce_fake
from rtx.fp4 import _check_sm12x, _packed_fp4_view
from rtx.kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm

from . import situ_axis_rng
from . import situ_down_save as ops


def weight_args(operands, out):
    a, b, sa, sb, f = operands
    m, n = out.shape
    k = 2 * a.shape[1]
    if (m, n) not in ((32 * 512, 128), (32 * 256, 512)) or k not in (512, 1024):
        raise ValueError("Expected E32 H128 dW")
    _check_buffers(
        out.device,
        operands,
        [
            ((m, k // 2), torch.uint8),
            ((32 * n, k // 2), torch.uint8),
            ((m, k // 16), torch.float8_e4m3fn),
            ((32 * n, k // 16), torch.float8_e4m3fn),
            ((2,), torch.float32),
        ],
    )
    if any(v.data_ptr() % 16 for v in (a, b, sa, sb)):
        raise ValueError("Expected aligned dW inputs")
    return (
        _packed_fp4_view(a),
        _packed_fp4_view(b),
        sa.view(m // 128, k // 128, 1024),
        sb.view(32 * n // 128, k // 128, 1024),
        out,
        f,
    )


def weight_op(operands, out):
    args = weight_args(operands, out)
    m, n = out.shape
    k = 2 * operands[0].shape[1]
    fn = compile_nvfp4_grouped_gemm(
        NVFP4Problem(m // 32, n, k),
        pingpong_config(fp4=True, tile_k=128),
        experts=32,
        outer_factor_mode="pair",
    )
    return lambda: fn(*args)


def main_args(x, extra, gate):
    return (
        *x,
        [] if gate else extra,
        "plain" if gate else "adjoint_paired_direct",
        16,
        gate,
        32,
        16,
        not gate,
    )


@torch.library.custom_op("rtx_study::branch_pair", mutates_args=(), device_types="cuda")
def pair(
    x: list[torch.Tensor],
    extra: list[torch.Tensor],
    w: list[torch.Tensor],
    gate: bool,
    first: bool,
) -> list[torch.Tensor]:
    if len(w) != 5 or len(x) != 5 or len(extra) != (3 if gate else 6):
        raise ValueError("Expected full dX or dHidden, and dW")
    device = x[0].device
    _check_sm12x(device)
    with torch.cuda.device(device):
        out = x[0].new_empty((w[0].shape[0], w[1].shape[0] // 32), dtype=torch.bfloat16)
        run = weight_op(w, out)
        results = []

        def primary():
            v = _product(*main_args(x, extra, gate))
            if gate:
                results.append(_reduce(v[0], *extra, False))
            else:
                results.extend(v)

        _launch_paired(primary, run, (*w, out), device, caller_first=first)
        return [*results, out]


@pair.register_fake
def fake_pair(x, extra, w, gate, first):
    v = _product_fake(*main_args(x, extra, gate))
    if gate:
        v = [_reduce_fake(v[0], *extra, False)]
    return [*v, _product_fake(*w, [], "plain", 16, True, 32)[0]]


class Fork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, weight, ids, inv, plan, mode):
        if not plan.dw_k128 or not plan.dx_k128 or ids.shape[1] not in (512, 1024):
            raise ValueError("Expected K128 E32 study")
        ctx.mode = mode
        return ops.DownSave.forward(ctx, x, g, w, weight, ids, inv, plan, "third")

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        f, gt, gst, wt, wst, x, eq, r, index, pre, q, s, weight, ids, inv, zt, zs = (
            ctx.saved_tensors
        )
        mode = ctx.mode
        e, c = ids.shape
        fa, fg, _, _ = f.split(1)
        a, b, p = index.numel() * 32, dy.numel() // 16, pre.numel() // 16
        if mode.endswith("rng"):
            ux = situ_axis_rng.draw_key(dy)
            uw = ux
            sgx = sgw = r[:128]
        else:
            coins, rw, rx, ux, uw = torch.rand(
                512 + a + b + 2 * p, device=dy.device, dtype=torch.float32
            ).split((512, a, b, p, p))
            _, _, sgx, sgw = coins.view(4, 128).unbind()
        qr, tr, g = ops._scatter_dy(
            dy.contiguous(), inv, ctx.plan.paired_mode == "paired_stream"
        )
        if mode.endswith("rng"):
            qt, sr, st, fr, ft = situ_axis_rng.down(g, index, r, tr, inv, ux)
        else:
            qt, sr, st, fr, ft = ops.direct(g, index, r, tr, inv, rx, rw, e)
        aux = [weight.flatten(), pre, sgx, sgw, q, s]
        hidden = [qr, wt, sr, wst, fr]
        down = [qt, zt, st, zs, ft]
        if mode[0] == "s":
            dd = _product(*down, [], "plain", 16, True, e)[0]
            qx, tx, qw, tw, dr = _product(*main_args(hidden, aux, False))
        else:
            qx, tx, qw, tw, dr, dd = pair(hidden, aux, down, False, mode[0] == "x")
        peaks = _gradient_peaks(tx, tw)
        ax, aw, ox, ow, xt, xs = ops.finish(
            tx, tw, peaks, ux, uw, fg, fa, [x, ids, eq], True
        )
        target = [qw, xt, aw, xs, ow]
        source = [qx, gt, ax, gst, ox]
        if mode[1] == "s":
            dx = _product(*source, [], "plain", 16, True, e)[0]
            dg = _product(*target, [], "plain", 16, True, e)[0]
            dx = _reduce(dx, ids, weight, inv, False)
        else:
            dx, dg = pair(source, [ids, weight, inv], target, True, mode[1] == "x")
        return (
            dx,
            dg.view(e, 256, -1),
            dd.view(e, -1, 128),
            dr.view(e, c),
            None,
            None,
            None,
            None,
        )


def choose(plan, mode):
    def layer(x, g, w, route):
        ids, weight, inv = route
        return Fork.apply(x, g, w, weight, ids, inv, plan, mode)

    return layer
