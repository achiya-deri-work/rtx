"""Matched sparse replacement for the SiTU training studies."""

import math
from dataclasses import asdict

import torch
from torch import nn

from rtx.experimental_mxfp8_glu import saved_situ, saved_situ_experts
from rtx.experimental_situ_eden import situ_eden
from rtx.experimental_situ_moe import (
    SHARED_SCHEDULE,
    SiTUExpertSchedule,
    situ_eden_routed_experts,
)
from rtx.models.decoder import situ_glu
from rtx.routing import BalancedRouter, RoutingKernelConfig

from .compare_situ_mx import mx_experts


class SparseSiTU(nn.Module):
    """One flat, exactly balanced pool with no padding."""

    def __init__(
        self,
        source,
        mode,
        *,
        count=32,
        hidden=128,
        shared=768,
        tokens=8192,
        top_k=4,
        fixed_weight_scale=False,
        plan=None,
        mx_variant=None,
    ):
        super().__init__()
        self.mode = mode
        self.shared_gate_tile = "128x64"
        device = source.down_proj.weight.device
        width = source.down_proj.weight.shape[0]
        if hidden not in (128, 256) or tokens * top_k % (count * 128):
            raise ValueError("Expected H128 or H256 with complete 128-row expert tiles")
        self.pool = tokens
        self.capacity = tokens * top_k // count
        self.square = hidden == 128
        self.mx_variant = 1 if self.square else 2
        if type(fixed_weight_scale) is not bool or (
            fixed_weight_scale and (not self.square or mode != "fixed")
        ):
            raise ValueError("Fixed outer weights require the NVFP4 square policy")
        self.fixed_weight_scale = fixed_weight_scale
        if mx_variant is not None:
            self.mx_variant = mx_variant
        self.router = BalancedRouter(
            width,
            count,
            top_k=top_k,
            device=device,
            autotune="off",
            config=RoutingKernelConfig(
                qb_backend="native_warp",
                metadata_backend="cute",
                quota_cache_items=4,
                quota_threads=256,
                quota_early_exit=True,
                flat_row_backend="warp",
                flat_column_shards_forward=8,
                flat_column_shards_backward=8,
            ),
        )

        def weight(shape, std):
            p = torch.empty(shape, device=device)
            nn.init.trunc_normal_(p, std=std, a=-2 * std, b=2 * std)
            return nn.Parameter(p.bfloat16())

        self.router.projection_weight = weight((64, width), source.initializer_range)
        self.gate_up = weight((count, 2 * hidden, width), source.initializer_range)
        self.down = weight((count, width, hidden), source.residual_initializer_range)
        self.shared_gate_up = weight((2 * shared, width), source.initializer_range)
        self.shared_down = weight((width, shared), source.residual_initializer_range)
        self.cfg = mx_experts(self.mx_variant, self.capacity)
        self.plan = SiTUExpertSchedule(
            adjoint="paired",
            down_peaks=True,
            packed_gather=True,
            partner_fusion="down",
            scatter_input=True,
            dx_k128=True,
            dw_k128=True,
            down_panel=width // 2,
        )

        if not self.square:
            self.plan = SiTUExpertSchedule(adjoint="wide_route", dx_panel=width // 2)

        if plan is not None:
            self.plan = SiTUExpertSchedule(**plan)

    def metadata(self):
        return {
            "count": self.gate_up.shape[0],
            "top_k": self.router.top_k,
            "hidden": self.down.shape[2],
            "shared": self.shared_down.shape[1],
            "pool": self.pool,
            "capacity": self.capacity,
            "router": asdict(self.router.config),
            "mx_variant": self.mx_variant,
            "nv_schedule": asdict(self.plan),
            "nv_shared": asdict(SHARED_SCHEDULE),
            "nv_rotation": 16,
            "nv_route_gradient": "hidden",
            "nv_square_weights": self.square,
            "nv_fixed_weight_scale": self.fixed_weight_scale,
        }

    def route(self, z):
        if getattr(self, "sinkhorn_length", None) is not None:
            from rtx._routing_sequence import pooled_route

            return pooled_route(self.router, z, self.sinkhorn_length)
        return self.router(z)

    def forward(self, x):
        z = x.flatten(0, 1)
        if z.shape[0] != self.pool:
            raise ValueError("Token count differs from the balanced capacity")
        route = self.route(z)
        gu, w = self.gate_up, self.down
        sg, sd = self.shared_gate_up, self.shared_down
        if self.mode == "bf16":
            ids, weights, inv = route
            g, u = (z[ids] @ gu.mT).chunk(2, -1)
            out = situ_glu(g, u, 4.0, 25.0) @ w.mT
            y = (out.float() * weights.unsqueeze(-1)).flatten(0, 1)[inv].sum(1)
            g, u = (z @ sg.T).chunk(2, -1)
            shared = situ_glu(g, u, 4.0, 25.0) @ sd.T
        elif self.mode == "mx":
            y = saved_situ_experts(z, gu, w, route, config=self.cfg)
            shared = saved_situ(z, sg, sd, gate_tile=self.shared_gate_tile)
        elif self.mode == "fixed":
            y = situ_eden_routed_experts(
                z,
                gu,
                w,
                route,
                schedule=self.plan,
                route_gradient="hidden",
                rotation_size=16,
                square_weights=self.square,
                fixed_weight_scale=self.fixed_weight_scale,
            )
            shared = situ_eden(z, sg, sd, schedule=SHARED_SCHEDULE, rotation_size=16)
        else:
            raise ValueError(self.mode)
        return (y + shared.float()).bfloat16().view_as(x)


@torch.no_grad()
def expert_step(master, buffer, gate_up):
    """Batched Torch Muon formula on independent gate, up or down matrices."""
    buffer.lerp_(master.grad, 1 - 0.95)
    x = master.grad.lerp(buffer, 0.95).bfloat16()
    if gate_up:
        x = x.view(-1, x.shape[1] // 2, x.shape[2])
    else:
        x = x.mT
    x.div_(x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7))
    for _ in range(5):
        gram = x @ x.mT
        update = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, update, x, beta=3.4445)
    lr = 3e-4
    scale = 0.2 * math.sqrt(max(x.shape[-2:]))
    master.mul_(1 - lr * 0.1).add_(
        x.view_as(master) if gate_up else x.mT, alpha=-lr * scale
    )
