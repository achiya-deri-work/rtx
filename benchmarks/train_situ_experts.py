"""Matched expert block for train_dense_situ --experts. One pooled batch."""

from rtx.experimental_ms_eden_mlp import forward_config
from rtx.fp4_mlp import nvfp4_mlp
from rtx.models.decoder import situ_glu
from rtx.moe import BalancedMoE, nvfp4_routed_experts


class Experts(BalancedMoE):
    """Routed H128 experts, top-4 and a shared expert at model width."""

    def __init__(
        self, mode, rotation_size=128, *, square_weights=False, width=512, count=16
    ):
        super().__init__(
            width,
            count,
            128,
            top_k=4,
            shared_hidden_features=width,
            backend="nvfp4_situ_eden",
            situ_route_gradient="hidden" if mode == "hidden" else "output",
            situ_rotation_size=rotation_size,
            situ_square_weights=square_weights,
            autotune="off",
            device="cuda",
        )
        self.mode = mode
        self.cfg = forward_config(width, four_over_six=True)

    def forward(self, x):
        z = x.flatten(0, 1)
        if self.mode in ("eden", "hidden"):
            return super().forward(z).view_as(x)
        route = self.router(z)
        gu, down = self.gate_up.weight, self.down.weight
        if self.mode == "fused_mx":
            # Match the routed benchmark and hold the shared expert fixed.
            import torch

            from rtx._nvfp4_moe import prepared
            from rtx.fp4 import _outer_tensor_scale

            outer = torch.cat([_outer_tensor_scale(t, "power2") for t in (z, gu, down)])
            y = prepared(
                z,
                gu,
                down,
                route,
                activation="situ",
                outer=outer,
                swiglu_pack="epilogue",
                fast_backward=True,
            )
            return self._with_shared(z, y, x.shape)
        sg, sd = self.shared_gate_up[0].weight, self.shared_down[0].weight
        if self.mode == "mx":
            y = nvfp4_routed_experts(
                z, gu, down, route, activation="situ", gate_scale="four_over_six"
            )
            shared = nvfp4_mlp(z, sg, sd, config=self.cfg)
        else:
            ids, weights, inv = route
            g, u = (z[ids] @ gu.mT).chunk(2, -1)
            out = situ_glu(g, u, 4.0, 25.0) @ down.mT
            y = (out.float() * weights.unsqueeze(-1)).flatten(0, 1)[inv].sum(1)
            g, u = (z @ sg.T).chunk(2, -1)
            shared = situ_glu(g, u, 4.0, 25.0) @ sd.T
        return (y + shared.float()).bfloat16().view_as(x)
