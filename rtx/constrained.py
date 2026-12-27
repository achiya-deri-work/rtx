"""Experimental, single-pool constrained routing adapted from BiMoE.

The integer decisions are detached. Selected log transport entries remain
differentiable through the finite KL-Dykstra iterations.
"""

import math
from typing import Literal, NamedTuple

import torch

from ._constrained_plan import adaptive
from ._grouped_lowp import routed
from ._nvfp4_moe import prepared as _prepared_nvfp4
from ._routing_reference import (
    _deterministic_tie_break,
    _quota_accept,
    selected_softmax,
)
from .moe import BalancedMoE
from .routing import BalancedRouter


class ConstrainedRouting(NamedTuple):
    expert_ids: torch.Tensor
    route_weights: torch.Tensor
    inverse: torch.Tensor
    mask: torch.Tensor


def constrained_capacity(
    tokens: int,
    experts: int,
    min_routes: int,
    max_routes: int,
    mean_routes: float,
    *,
    mean_policy: Literal["nearest", "exact"] = "nearest",
) -> int:
    """Choose equal integer capacity on real tokens, without dummy-token work."""
    if tokens <= 0 or experts <= 0 or not 1 <= min_routes <= max_routes <= experts:
        raise ValueError("Require N,E>0 and 1 <= min_routes <= max_routes <= E")
    if not math.isfinite(mean_routes) or not min_routes <= mean_routes <= max_routes:
        raise ValueError("mean_routes must be finite and within the token bounds")
    if mean_policy not in ("nearest", "exact"):
        raise ValueError("mean_policy must be 'nearest' or 'exact'")
    lower = (tokens * min_routes + experts - 1) // experts
    upper = tokens * max_routes // experts
    if lower > upper:
        raise ValueError(
            "No equal integer expert capacity satisfies these token bounds"
        )
    requested = tokens * mean_routes / experts
    nearest = math.floor(requested + 0.5)
    if mean_policy == "exact" and not math.isclose(
        requested, nearest, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("Exact mean requires N * mean_routes divisible by E")
    return min(upper, max(lower, nearest))


def bounded_log_transport(
    allocation_scores: torch.Tensor,
    *,
    min_routes: int,
    max_routes: int,
    capacity: int,
    iterations: int = 8,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Finite log-domain KL-Dykstra sweeps over rows, columns and the unit box.

    Rows have bounded mass, columns target C, and each edge has mass <=1.
    Finite sweeps need not satisfy all soft marginals simultaneously. Integer
    selection/repair, rather than this relaxation, enforces the hard contract.
    """
    if (
        allocation_scores.ndim != 2
        or iterations <= 0
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Invalid transport matrix, iteration count or temperature")
    n, e = allocation_scores.shape
    if not 1 <= min_routes <= max_routes <= e or not 1 <= capacity <= n:
        raise ValueError("Invalid transport bounds/capacity")
    if not n * min_routes <= e * capacity <= n * max_routes:
        raise ValueError("Infeasible transport marginals")
    value = allocation_scores / temperature
    row_correction = torch.zeros((n, 1), device=value.device, dtype=value.dtype)
    col_correction = torch.zeros((1, e), device=value.device, dtype=value.dtype)
    box_correction = torch.zeros_like(value)
    for _ in range(iterations):
        row_input = value + row_correction
        mass = torch.logsumexp(row_input, dim=1, keepdim=True)
        shift = mass.clamp(math.log(min_routes), math.log(max_routes)) - mass
        value = row_input + shift
        row_correction = -shift
        col_input = value + col_correction
        shift = math.log(capacity) - torch.logsumexp(col_input, dim=0, keepdim=True)
        value = col_input + shift
        col_correction = -shift
        box_input = value + box_correction
        value = box_input.clamp_max(0.0)
        box_correction = box_input.clamp_min(0.0)
    return value


def token_degrees(expert_token_ids: torch.Tensor, tokens: int) -> torch.Tensor:
    return torch.zeros(
        tokens, device=expert_token_ids.device, dtype=torch.int64
    ).scatter_add(
        0, expert_token_ids.flatten(), torch.ones_like(expert_token_ids.flatten())
    )


def coverage_repair_step(
    scores,
    current,
    degrees,
    active_rounds,
    min_routes: int,
    max_routes: int,
    *,
    early=False,
):
    """Distinct replacements per expert, with donor/receiver token quotas."""
    n, e = scores.shape
    count = min(current.shape[1], max(8, (current.shape[1] + 31) // 32))
    pool_size = min(n, max(2 * current.shape[1], 32))
    lower_phase = (degrees < min_routes).any()
    give = torch.where(
        lower_phase,
        (degrees - min_routes).clamp_min(0),
        (degrees - max_routes).clamp_min(0),
    )
    need = torch.where(
        lower_phase,
        (min_routes - degrees).clamp_min(0),
        (max_routes - degrees).clamp_min(0),
    )
    held = torch.zeros((n, e), device=scores.device, dtype=torch.bool).scatter(
        0, current.T, True
    )
    donor_scores = scores.T.gather(1, current).masked_fill(
        give[current] <= 0, float("inf")
    )
    donor_values, source_slots = torch.sort(donor_scores, dim=1, stable=True)
    donor_values, source_slots = donor_values[:, :count], source_slots[:, :count]
    sources = current.gather(1, source_slots)
    pool_values, pool_tokens = torch.topk(
        scores.masked_fill(held | (need[:, None] <= 0), float("-inf")), pool_size, dim=0
    )
    if early:
        targets, target_values = pool_tokens[:count].T, pool_values[:count].T
    else:
        expert = torch.arange(e, device=scores.device, dtype=torch.int64)[None, :]
        # Data-dependent int64 token indices avoid the old folded-arange overflow.
        multiplier = ((expert + 1) * 15427 + 12345) % 104729
        rotation = ((expert + 1) * 10457 + 713) % 104729
        hashed = ((pool_tokens + 1) * multiplier + active_rounds * rotation) % 104729
        diverse = torch.topk(
            hashed.float().masked_fill(~torch.isfinite(pool_values), float("-inf")),
            count,
            dim=0,
        ).indices
        targets = torch.where(
            active_rounds >= 4, pool_tokens.gather(0, diverse), pool_tokens[:count]
        ).T
        target_values = torch.where(
            active_rounds >= 4, pool_values.gather(0, diverse), pool_values[:count]
        ).T
    gains = (target_values - donor_values).flatten()
    source_ok = _quota_accept(sources.flatten(), gains, give)
    target_ok = _quota_accept(
        targets.flatten(), gains.masked_fill(~source_ok, float("-inf")), need
    )
    accepted = source_ok & target_ok & torch.isfinite(gains)
    updated = current.scatter(
        1, source_slots, torch.where(accepted.reshape(e, count), targets, sources)
    )
    moved = accepted.to(torch.int64)
    new_degrees = degrees.scatter_add(0, sources.flatten(), -moved).scatter_add(
        0, targets.flatten(), moved
    )
    active = ((degrees < min_routes) | (degrees > max_routes)).any()
    return updated, new_degrees, active_rounds + active.to(torch.int64)


@torch.library.custom_op("rtx_routing::constrained_schedule", mutates_args=())
def _schedule(
    scores: torch.Tensor, capacity: int, lower: int, upper: int, rounds: int
) -> torch.Tensor:
    n, e = scores.shape
    if (
        not 1 <= lower <= upper <= e
        or not n * lower <= e * capacity <= n * upper
        or rounds < 1
    ):
        raise ValueError("Infeasible routing budget")
    torch._assert_async(torch.isfinite(scores).all(), "Nonfinite routing scores")
    ordered = scores + _deterministic_tie_break(
        n, e, device=scores.device, magnitude=1e-6
    )
    ids = torch.topk(ordered, capacity, dim=0).indices.T.clone(
        memory_format=torch.contiguous_format
    )
    degrees = token_degrees(ids, n)
    phase = scores.new_zeros((), dtype=torch.int64)
    for _ in range(rounds):
        if scores.device.type == "cpu" and bool(
            ((degrees >= lower) & (degrees <= upper)).all()
        ):
            break
        ids, degrees, phase = coverage_repair_step(
            ordered, ids, degrees, phase, lower, upper
        )
    torch._assert_async(
        ((degrees >= lower) & (degrees <= upper)).all(),
        "Constrained repair budget exhausted",
    )
    return ids


@_schedule.register_fake
def _fake_schedule(scores, capacity, lower, upper, rounds):
    return scores.new_empty((scores.shape[1], capacity), dtype=torch.int64)


def constrained_metadata(
    log_transport, expert_token_ids, *, max_routes: int, degrees=None
) -> ConstrainedRouting:
    """Exactly EC expert slots; only inverse metadata is padded to max_routes."""
    n, _ = log_transport.shape
    e, c = expert_token_ids.shape
    flat = expert_token_ids.flatten()
    order = torch.argsort(flat, stable=True)
    sorted_tokens = flat[order]
    if degrees is None:
        degrees = token_degrees(expert_token_ids, n)
    starts = degrees.cumsum(0) - degrees
    ranks = torch.arange(flat.numel(), device=flat.device) - starts[sorted_tokens]
    positions = sorted_tokens * max_routes + ranks
    inverse = torch.full(
        (n * max_routes,), -1, device=flat.device, dtype=torch.int64
    ).scatter(0, positions, order)
    inverse = inverse.reshape(n, max_routes)
    mask = inverse >= 0
    safe = inverse.clamp_min(0)
    selected = log_transport.gather(1, safe // c).masked_fill(~mask, float("-inf"))
    weights = selected_softmax(selected)
    # Each expert slot occurs once. Keep padded entries out of the scatter
    # so thousands of zeros never contend on slot zero.
    expert_weights = (
        weights.new_empty(e * c)
        .scatter(0, order, weights.flatten()[positions])
        .reshape(e, c)
    )
    return ConstrainedRouting(expert_token_ids, expert_weights, inverse, mask)


class ConstrainedRouter(BalancedRouter):
    """Equal slots per expert with bounded, variable routes per token. One [N,D] pool."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        *,
        min_routes: int = 3,
        max_routes: int = 8,
        mean_routes: float = 4.0,
        mean_policy: str = "nearest",
        router_dim: int = 64,
        temperature: float = 1.0,
        transport_iterations: int = 8,
        repair_rounds: int = 64,
        repair_execution: str = "adaptive",
        affinity_precision: str = "fp32",
        device=None,
        dtype=torch.bfloat16,
    ):
        if any(
            type(i) is not int or i <= 0
            for i in (min_routes, max_routes, transport_iterations, repair_rounds)
        ):
            raise ValueError(
                "Route bounds and iteration budgets must be positive integers"
            )
        if (
            not 1 <= min_routes <= mean_routes <= max_routes <= num_experts
            or mean_policy not in ("nearest", "exact")
        ):
            raise ValueError("Invalid constrained mean or bounds")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Expected finite positive temperature")
        super().__init__(
            d_model,
            num_experts,
            top_k=max_routes,
            router_dim=router_dim,
            repair_rounds=repair_rounds,
            autotune="off",
            affinity_precision=affinity_precision,
            device=device,
            dtype=dtype,
        )
        self.min_routes, self.max_routes = min_routes, max_routes
        self.mean_routes, self.mean_policy = float(mean_routes), mean_policy
        if repair_execution not in ("fixed", "adaptive"):
            raise ValueError("repair_execution must be fixed or adaptive")
        self.repair_execution = repair_execution
        self.temperature, self.transport_iterations = temperature, transport_iterations

    def _capacity(self, n):
        return constrained_capacity(
            n,
            self.num_experts,
            self.min_routes,
            self.max_routes,
            self.mean_routes,
            mean_policy=self.mean_policy,
        )

    def transport(self, x):
        scores = self.log_affinities(x).float()
        return bounded_log_transport(
            scores,
            min_routes=self.min_routes,
            max_routes=self.max_routes,
            capacity=self._capacity(x.shape[0]),
            iterations=self.transport_iterations,
            temperature=self.temperature,
        )

    def forward(self, x) -> ConstrainedRouting:
        logp = self.transport(x)
        args = (
            logp.detach().contiguous(),
            self._capacity(x.shape[0]),
            self.min_routes,
            self.max_routes,
            self.repair_rounds,
        )
        if x.is_cuda and self.repair_execution == "adaptive":
            torch._assert_async(torch.isfinite(logp).all(), "Nonfinite routing scores")
            ids, loads, _ = adaptive(*args)
            torch._assert_async(
                ((loads >= self.min_routes) & (loads <= self.max_routes)).all(),
                "Constrained repair budget exhausted",
            )
        else:
            ids = _schedule(*args)
            loads = None
        return constrained_metadata(
            logp, ids, max_routes=self.max_routes, degrees=loads
        )

    def autotune_(self, *args, **kwargs):
        raise NotImplementedError("Constrained scheduling uses a fixed repair budget")

    def extra_repr(self):
        return (
            f"d_model={self.d_model}, num_experts={self.num_experts}, min_routes={self.min_routes}, "
            f"max_routes={self.max_routes}, mean_routes={self.mean_routes}, mean_policy={self.mean_policy!r}, "
            f"repair_execution={self.repair_execution!r}"
        )


class ConstrainedMoE(BalancedMoE):
    """Experimental variable-degree SwiGLU layer with independent shared experts.

    Expects one contiguous BF16 [tokens, d_model] pool. CUDA routed projections
    use fixed grouped schedules and MXFP8 backward. Use backend='bf16' or
    'torch' for BF16 projections with the same constrained router. Shared experts follow BalancedMoE.
    """

    def __init__(
        self,
        d_model,
        num_experts,
        expert_hidden_features,
        *,
        shared_hidden_features,
        num_shared_experts=1,
        min_routes=3,
        max_routes=8,
        mean_routes=4.0,
        mean_policy="nearest",
        router_dim=64,
        temperature=1.0,
        transport_iterations=8,
        repair_rounds=64,
        repair_execution="adaptive",
        affinity_precision="fp32",
        backend="mxfp8",
        nvfp4_gate_scale="amax",
        situ_route_gradient="output",
        situ_rotation_size=128,
        situ_square_weights=False,
        situ_fixed_weight_scale=False,
        situ_shared_rotation_size=128,
        device=None,
        dtype=torch.bfloat16,
    ):
        if backend not in ("torch", "bf16") and (d_model % 128 or expert_hidden_features % 128):
            raise ValueError("Grouped projections require widths divisible by 128")
        super().__init__(
            d_model,
            num_experts,
            expert_hidden_features,
            top_k=max_routes,
            shared_hidden_features=shared_hidden_features,
            num_shared_experts=num_shared_experts,
            router_dim=router_dim,
            backend=backend,
            nvfp4_gate_scale=nvfp4_gate_scale,
            situ_route_gradient=situ_route_gradient,
            situ_rotation_size=situ_rotation_size,
            situ_square_weights=situ_square_weights,
            situ_fixed_weight_scale=situ_fixed_weight_scale,
            situ_shared_rotation_size=situ_shared_rotation_size,
            device=device,
            dtype=dtype,
            autotune="off",
            router_options={
                "min_routes": min_routes,
                "max_routes": max_routes,
                "mean_routes": mean_routes,
                "mean_policy": mean_policy,
                "temperature": temperature,
                "transport_iterations": transport_iterations,
                "repair_rounds": repair_rounds,
                "repair_execution": repair_execution,
                "affinity_precision": affinity_precision,
            },
        )

    def _make_router(self, router_dim, device, dtype, options):
        return ConstrainedRouter(
            self.d_model,
            self.num_experts,
            router_dim=router_dim,
            device=device,
            dtype=dtype,
            **options,
        )

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError(
                "ConstrainedMoE expects a single [tokens,d_model] routing pool"
            )
        x, _ = self._input_layout(x, None)
        route = self.router(x)
        if hasattr(self, '_rtx_routed'):
            return self._with_shared(x, self._rtx_routed.routed(x, route), x.shape)
        if self.backend == "nvfp4_situ_eden":
            y = self._situ_routed(x, route, 0)
        elif self.backend == "nvfp4":
            y = _prepared_nvfp4(
                x, self.gate_up.weight, self.down.weight, route, self.nvfp4_gate_scale
            )
        else:
            backend = "torch" if self.backend == "bf16" else self.backend
            y = routed(x, self.gate_up.weight, self.down.weight, route, backend)
        return self._with_shared(x, y, x.shape)

    def extra_repr(self):
        return (
            f"{self.router.extra_repr()}, backend={self.backend!r}, "
            f"expert_hidden_features={self.expert_hidden_features}, num_shared_experts={self.num_shared_experts}"
        )

    def _check_tuning_pool(self, x, cu):
        if self.backend != "nvfp4_situ_eden":
            raise NotImplementedError("ConstrainedMoE uses fixed schedules")
        if x is None or x.ndim != 2 or cu is not None:
            raise ValueError("Expected a single [tokens,d_model] routing pool")

    def autotune_(self, x=None, **kwargs):
        self._check_tuning_pool(x, kwargs.get("cu_seqlens"))
        return super().autotune_(x, **kwargs)

    def autotune_experts_(self, x=None, **kwargs):
        self._check_tuning_pool(x, kwargs.get("cu_seqlens"))
        return super().autotune_experts_(x, **kwargs)
