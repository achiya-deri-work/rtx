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
            y = r._routed(x, plan, route, prepared=(eq, f, *r.data[1:], *aux[:4]))
            z = d._dense(x, shared, None, prepared=(eq, df, *d.data[1:], *aux[4:]))
        else:
            y = r._routed(x, plan, route)
            z = d._dense(x, shared, None)
        return (y + z.float()).bfloat16()
