"""Layer-local routing for the fixed 64 by 512 bidirectional E128 study."""

import torch
from torch import nn

from ._routing_sequence import _Transport, pooled_route
from .experimental_parallel_qb import _assign, _shifted_affinity, route
from .routing import BalancedRouter, RoutingKernelConfig


class E128Router(BalancedRouter):
    """Five per-sequence Sinkhorn steps, then four equal hard assignment pools.

    Flat inputs must contain 64 contiguous 512-token samples in batch order.
    The bias parameter is relative to -2. The gain and bias remain trainable.
    This experimental recipe is fixed and does not participate in router tuning.
    """

    fixed_batch_shape = (64, 512)
    _policy = "bidi-e128-k4-s512-b64-pools4-price1-bias-2-v1"

    def __init__(self, d_model: int, *, device=None):
        super().__init__(
            d_model,
            128,
            top_k=4,
            router_dim=64,
            dual_iterations=1,
            affinity_precision="bf16_fp32",
            affinity_layout="row_broadcast",
            backend="cute",
            autotune="off",
            device=device,
            config=RoutingKernelConfig(
                qb_backend="native_warp_fused",
                qb_threads=256,
                metadata_backend="cute",
                quota_cache_items=4,
                quota_threads=256,
                quota_early_exit=True,
                flat_row_backend="warp_cached",
                flat_column_shards_forward=8,
                flat_column_shards_backward=8,
                packed_row_backend="warp",
            ),
        )

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        w = torch.empty_like(self.projection_weight, dtype=torch.float32)
        self.projection_weight.copy_(
            nn.init.trunc_normal_(w, std=0.02, a=-0.04, b=0.04)
        )

    @classmethod
    def from_router(cls, router):
        """Adopt an existing router's four parameters without changing their values."""
        if type(router) is not BalancedRouter or (
            router.num_experts,
            router.top_k,
            router.router_dim,
            router.rms_epsilon,
        ) != (128, 4, 64, 1e-6):
            raise ValueError(
                "Expected a standard E128 top-four router with 64 features and epsilon 1e-6"
            )
        result = cls(router.d_model, device="meta")
        for name, spec in list(result.named_parameters()):
            p = getattr(router, name)
            if (
                p.dtype != spec.dtype
                or p.shape != spec.shape
                or p.device != router.projection_weight.device
            ):
                raise ValueError(f"Incompatible E128 router parameter {name}")
            setattr(result, name, p)
        return result.train(router.training)

    def for_inference(self, batch_size: int):
        """Freeze an independent copy for a power-of-two batch of 512-token samples.

        Preserve 16-sample quota pools. A shorter batch has a single smaller
        pool, so predictions may depend on which other samples are present.
        """
        from copy import deepcopy

        if type(batch_size) is not int or batch_size not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError("Expected an E128 batch of 1, 2, 4, 8, 16, 32 or 64")
        router = deepcopy(self).requires_grad_(False).eval()
        router.fixed_batch_shape = (batch_size, 512)
        router._prefill = True
        return router

    _prefill = False

    def get_extra_state(self):
        return self._policy

    def set_extra_state(self, state):
        if state != self._policy:
            raise ValueError("E128 checkpoint routing policy mismatch")

    def _check_input(self, x, cu_seqlens=None):
        if (
            cu_seqlens is not None
            or x.shape != (self.fixed_batch_shape[0] * 512, self.d_model)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not x.is_cuda
            or x.device != self.projection_weight.device
        ):
            raise ValueError(
                f"E128 requires flat contiguous CUDA BF16 [{self.fixed_batch_shape[0] * 512},D] without offsets"
            )

    def log_affinities(self, x):
        return _shifted_affinity(self, x)

    def transport(self, x):
        self._check_input(x)
        return _Transport.apply(
            self.log_affinities(x).contiguous(),
            512,
            self.top_k,
            self.sinkhorn_iterations,
            tuple(self.config.to_token()),
        )[0]

    def forward(self, x, *, cu_seqlens=None):
        self._check_input(x, cu_seqlens)
        if self._prefill:
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("E128 prefill requires inference")

            def assign(scores, owner):
                return _assign(scores, owner, 1)

            return pooled_route(self, x, 512, assigner=assign)
        return route(self, x, price_steps=1, bias_offset=-2.0)

    def autotune_(self, *args, **kwargs):
        raise ValueError("E128Router has a fixed routing schedule")

    def extra_repr(self):
        batch, length = self.fixed_batch_shape
        return (
            super().extra_repr()
            + f", batch={batch}x{length}, pools={max(1, batch // 16)}, price_steps=1, bias_offset=-2"
        )
