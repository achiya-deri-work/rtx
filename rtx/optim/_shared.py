"""Feed shared and routed SiTU from the same token equalizers and codes."""

from dataclasses import replace

import torch
from torch import Tensor


@torch.library.custom_op("rtx::optim_scatter_shared", mutates_args=(), device_types="cuda")
def _scatter(x: Tensor, f: Tensor, r: Tensor, inverse: Tensor, warps: int) -> list[Tensor]:
    from ..experimental_situ_eden import _check_buffers
    from ..kernels.mxfp8_saved import launch
    from ..kernels.situ_grouped_scatter import WarpScatter

    n, d = x.shape
    k = inverse.size(1)
    if min(n, d, k) < 1 or d % 256 or n % 128 or n * d * k >= 2**31:
        raise ValueError("Expected full 128-token tiles and 256-channel panels")
    _check_buffers(
        x.device,
        [x, f, r, inverse],
        [((n, d), torch.bfloat16), ((4,), torch.float32), ((n,), torch.float32), ((n, k), torch.int64)],
    )
    if x.data_ptr() % 16:
        x = x.clone()
    out = _fake(x, f, r, inverse, warps)
    launch(WarpScatter(d, k, warps=warps), n, d, x, f, r, inverse, *out)
    return out


@_scatter.register_fake
def _fake(x, f, r, inverse, warps):
    from ..experimental_situ_eden import _alloc
    from ..experimental_situ_moe import _scatter_fake

    return [*_scatter_fake(x, f, r, inverse), *_alloc(x, *x.shape)]


class Shared:
    kind = "joint_experts"

    def __init__(self, routed, dense):
        self.routed = routed
        self.dense = dense
        self.edges = (*routed.edges, *dense.pair.edges)
        self.policy = "auto"

    def __call__(self, x, route):
        r, d = self.routed, self.dense.pair
        if (
            self.policy == "separate"
            or (not r.square and not getattr(r, "delayed", False))
            or len(route) != 3
            or x.size(0) % 128
            or x.size(1) % 256
            or route[2].size(1) > 8
            or route[0].size(1) % 128
            or route[0].numel() != route[2].numel()
            or route[2].numel() * x.size(1) >= 2**31
        ):
            return None
        plan = r.search.select(r, x, r.plan, r._routed, route)
        shared = d.search.select(d, x, self.dense.plan, d._dense)
        seed = (plan, shared, 0)
        if self.policy == "auto":
            option = self.search.select(self, x, seed, self.run, route)
        else:
            option = (replace(plan, scatter_input=True, weights_first=True), shared, 4)
        return self.run(x, option, route)

    def run(self, x, option, route):
        from .._frozen_situ import _input_factors

        r, d = self.routed, self.dense.pair
        plan, shared, warps = option
        if warps:
            eq, f = _input_factors(x.detach(), r.data[0], torch.compiler.is_compiling())
            aux = _scatter(x.detach(), f, eq, route[2], warps)
            df = torch.stack((f[0], d.data[0][0], f[2], d.data[0][1]))
            # The shared operand is also the compact saved input for routed
            # dW. Keep one token copy even when the two branches use
            # different rotations in backward.
            saved = aux if r.save_tokens else aux[:4]
            y = r._routed(x, plan, route, prepared=(eq, f, *r.data[1:], *saved))
            z = d._dense(x, shared, None, prepared=(eq, df, *d.data[1:], *aux[4:]))
        else:
            y = r._routed(x, plan, route)
            z = d._dense(x, shared, None)
        return (y + z.float()).bfloat16()


@torch.library.custom_op(
    "rtx_experimental::situ_shared_round", mutates_args=(), device_types="cuda"
)
def _shared_round(
    weight: list[torch.Tensor], grad: list[torch.Tensor], gate: bool, tile: str
) -> list[torch.Tensor]:
    """Round both adjoints and rotate the weight while reusing the saved dW input."""
    from ..experimental_situ_eden import _aligned, _check_buffers, _join_spec, _TILES
    from ..kernels.mxfp8_saved import launch
    from ..kernels.situ_eden import prepare
    from ..kernels.situ_square_weights import ReusePack

    tmp, maximum, draws, outer = grad
    if tile not in _TILES or len(weight) != 7:
        raise ValueError("Expected packed shared SiTU weights")
    _aligned(tmp.size(0), tmp.size(1) * 16)
    _check_buffers(weight[0].device, grad, [
        (tmp.shape, torch.bfloat16), ((1,), torch.float32),
        (tmp.shape, torch.float32), ((1,), torch.float32),
    ])
    if tmp.data_ptr() % 8 or draws.data_ptr() % 16:
        raise ValueError("Expected aligned shared SiTU scales")
    op, m, k, params, out = _join_spec(
        *weight, "partner_z_gu" if gate else "partner_down",
        *_TILES[tile], True, 1, None, 0, False, 128,
    )
    dst, factors = out[2].new_empty(tmp.shape), outer.new_empty(2)
    other = prepare("partner_z", *tmp.shape, pack_scales=True)
    launch(ReusePack(op, other), m, k, *params, tmp, maximum, draws, dst, factors, outer)
    return [*out, dst, factors]


@_shared_round.register_fake
def _shared_round_fake(weight, grad, gate, tile):
    from ..experimental_situ_eden import _partner_buffers

    out = _partner_buffers(*weight[:3], weight[4], 1, weight[0].size(0))
    return [*out, out[2].new_empty(grad[0].shape), grad[3].new_empty(2)]


@torch.library.custom_op(
    "rtx_experimental::situ_save_partners", mutates_args=(), device_types="cuda"
)
def _save_partners(
    args: list[torch.Tensor], x_tile: str, z_tile: str, k128: bool, overlap: bool
) -> list[torch.Tensor]:
    """Schedule down and its activation saves together at the last use of Z."""
    from ..experimental_ms_eden import _launch_paired
    from ..experimental_situ_eden import _aligned, _alloc, _check_buffers, _run_product, _TILES
    from ..kernels.mxfp8_saved import launch
    from ..kernels.situ_eden import JointPartners, prepare

    x, sx, fx, z, sz, fz, signs, w, sw, factors = args
    m, k, h = x.size(0), 2 * x.size(1), 2 * z.size(1)
    _aligned(m, k)
    _aligned(m, h)
    if (x.data_ptr() | z.data_ptr()) % 4 or x_tile not in _TILES or z_tile not in _TILES:
        raise ValueError("Expected aligned dW partners and valid transpose tiles")
    spec = []
    for width in (k, h):
        spec.extend([
            ((m, width // 2), torch.uint8), ((m, width // 16), torch.float8_e4m3fn),
            ((1,), torch.float32),
        ])
    _check_buffers(x.device, args[:7], [*spec, ((512,), torch.float32)])
    out = [*_alloc(x, k, m), *_alloc(z, h, m)]
    operations = [
        prepare("partner_z", cols=cols, vpl=vpl)
        for cols, vpl in (_TILES[x_tile], _TILES[z_tile])
    ]
    result = []

    def down():
        result.extend(_run_product(
            z, w, sz, sw, factors, [], "plain", 16, k128, 1, 128, False, True
        ))

    def save():
        launch(
            JointPartners(*operations, m, k, m, h), m, k,
            x, sx, fx, signs[384:], *out[:2], z, sz, fz, signs[:128], *out[2:],
        )

    if overlap:
        _launch_paired(down, save, (*args[:7], *out), x.device, caller_first=True)
    else:
        down()
        save()
    return [*result, *out]


@_save_partners.register_fake
def _save_partners_fake(args, x_tile, z_tile, k128, overlap):
    from ..experimental_situ_eden import _alloc

    x, z = args[0], args[3]
    return [
        x.new_empty((x.size(0), args[7].size(0)), dtype=torch.bfloat16),
        *_alloc(x, x.size(1) * 2, x.size(0)), *_alloc(z, z.size(1) * 2, z.size(0)),
    ]


def _project(plan, gate, grad, weight, saved, signs, draws, aux):
    from ..experimental_situ_eden import _gradient_peaks, _join, _paired_products, _product, _TILES

    qx, tx, qw, tw = grad
    sx, sw = signs
    rx, rw = draws
    mx, mw = _gradient_peaks(tx, tw).split(1)
    tile = plan.gu_tile if gate else plan.down_tile
    wt = plan.gu_dw_tile if gate else plan.down_dw_tile
    first = [*weight, sx, tx, mx, rx.view_as(tx)]
    second = [tw, mw, rw.view_as(tw)]
    if plan.prepare_dw:
        xb, xsb, xsa, xf, wsa, wf = _shared_round(first, [*second, saved[2]], gate, tile)
        wb, wsb = saved[:2]
    else:
        mode = "partner_z_gu" if gate else "partner_down"
        xb, xsb, xsa, xf = _join(*first, mode, *_TILES[tile], True)
        other = plan.x_tile if gate else plan.z_tile
        wb, wsb, wsa, wf = _join(*saved, sw, *second, "partner_z", *_TILES[other], True)
    if gate:
        xf = (xf[0] * xf[1]) / aux[0]
        aux = []
    primary = [qx, xb, xsa, xsb, xf]
    weight_grad = [qw, wb, wsa, wsb, wf]
    overlap = plan.overlap_gu if gate else plan.overlap_down
    if overlap:
        return _paired_products(
            [*primary, *aux], weight_grad, "row_restore" if gate else "wide_refine",
            wt, False, False,
        )
    dw = _product(*weight_grad, [], wt, 16)[0]
    mode = "row_restore" if gate else "adjoint_keep_v16_bank_refine"
    return [dw, *_product(*primary, aux, mode, 16)]


def shared_backward(plan, dy, r, pre, a, b, w, z, signs=None):
    """Full gradients for the optimizer-owned shared RHT128 SiTU expert."""
    from ..experimental_situ_eden import _dual_gradient

    n, p = dy.numel() // 16, pre.numel() // 16
    if signs is None:
        draw = torch.rand(512 + 2 * (n + p), device=dy.device, dtype=torch.float32)
        signs, draws = draw.split((512, 2 * (n + p)))
    else:
        draws = torch.rand(2 * (n + p), device=dy.device, dtype=torch.float32)
    sw, sx, sgx, sgw = signs.split(128)
    rw, rx, rgx, rgw = draws.split((n, n, p, p))
    grad = _dual_gradient(dy, sx, sw, plan.rht128_threads)
    dd, *hidden = _project(plan, False, grad, w, z, (sx, sw), (rx, rw), [r, pre, sgx, sgw])
    dg, dx = _project(plan, True, hidden, b, a, (sgx, sgw), (rgx, rgw), [r])
    return dx, dg, dd


def forward_plan(seed):
    from ..experimental_situ_eden import _DENSE_FIELDS, _Dual128Plan

    plan = _Dual128Plan(**{key: getattr(seed, key) for key in _DENSE_FIELDS})
    return replace(
        plan, prepare_dw=True, overlap_down=True, overlap_gu=True,
        pack_scales=True, down_dw_tile="64x128", gu_dw_tile="64x128",
    )
