"""Isolate hard routing from differentiable arithmetic on a compiled training block."""

import torch
from torch import nn

from rtx._routing_reference import routing_metadata
from rtx.routing import BalancedRouting

from .model_autotune import capture, compare
from .refine_transformer_block import Bound


class RecordAssignments(nn.Module):
    """Use the inverse written by the measured graph, including on replay."""

    def __init__(self, router, x):
        super().__init__()
        self.inner = router
        self.register_buffer(
            "inverse",
            torch.empty((len(x), router.top_k), device=x.device, dtype=torch.int64),
            persistent=False,
        )

    @property
    def projection_weight(self):
        return self.inner.projection_weight

    def _flat(self, x, spec):
        route = self.inner._flat(x, spec)
        self.inverse.copy_(route.inverse)
        return route

    def forward(self, x, *, cu_seqlens=None):
        route = self.inner(x, cu_seqlens=cu_seqlens)
        self.inverse.copy_(route.inverse)
        return route


class FixedAssignments(nn.Module):
    """Keep token choices, recompute transport and selected softmax on each arm."""

    def __init__(self, router, ids):
        super().__init__()
        self.inner = router
        self.register_buffer("ids", ids, persistent=False)

    @property
    def projection_weight(self):
        return self.inner.projection_weight

    def forward(self, x, *, cu_seqlens=None):
        if cu_seqlens is not None or len(x) != len(self.ids):
            raise ValueError("expected one unpadded routing pool")
        return self._flat(x, None)

    def _flat(self, x, spec):
        logp, _ = self.inner._transport(x, spec)
        return BalancedRouting(
            *routing_metadata(logp, self.ids, num_real_tokens=x.shape[0])
        )


def metrics(names, ref, values):
    norms = torch.stack(
        [
            torch.stack(
                (a.float().norm(), b.float().norm(), (a.float() - b.float()).norm())
            )
            for a, b in zip(ref, values, strict=True)
        ]
    )
    if not norms.isfinite().all():
        raise FloatingPointError("nonfinite gradient norm")
    relative = norms[:, 2] / norms[:, 0].clamp_min(1.0e-10)
    return {
        "aggregate": compare(ref, values),
        "norms": norms.tolist(),
        "relative": relative.tolist(),
        "worst": names[relative.argmax().item()],
    }


def probe(
    block,
    plan,
    fixed,
    tables,
    batches,
    gradients,
    router_trial,
    names,
    dynamic,
    observed,
):
    other = fixed.block if router_trial else fixed
    n = len(batches[0])
    r = other.ffn.router
    if n * r.top_k % r.num_experts:
        raise ValueError("probe requires unpadded tokens")
    capacity = n * r.top_k // r.num_experts

    def prefix(x, schedule, router, spec=None):
        branch = block.attn(block.pre(x.float()).bfloat16(), plan=schedule, **tables)
        z = block.mid((x + branch).float()).bfloat16()
        route = router(z) if spec is None else router._flat(z, spec)
        return z, route.inverse // capacity, router._transport(z, spec)[0]

    run = torch.compile(
        prefix,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )
    saved = []
    result = []
    for x, (measured, control) in zip(batches, observed, strict=True):
        z, tuned_ids, scores = run(
            x, plan.attention, block.ffn.router, plan._ffn.routing
        )
        ref_plan = (
            plan.attention
            if router_trial
            else type(plan.attention)(plan.attention.signature, 0)
        )
        ref_z, ids, ref_scores = run(x, ref_plan, other.ffn.router)
        control = control // capacity
        measured = measured // capacity
        mismatch = int(
            (control != ids).any(1).sum() + (measured != tuned_ids).any(1).sum()
        )
        ids, tuned_ids = control, measured
        delta = (tuned_ids.sort(1).values != ids.sort(1).values).any(1)
        top = ref_scores.topk(r.top_k + 1, dim=1).values
        gaps = top[:, -2] - top[:, -1]
        result.append(
            {
                "prefix_mismatch": mismatch,
                "changed": int(delta.sum()),
                "max_transport_delta": (scores - ref_scores).abs().max().item(),
                "median_gap": gaps.median().item(),
                "changed_median_gap": gaps[delta].median().item()
                if delta.any()
                else None,
                "input_relative": (
                    (z.float() - ref_z.float()).norm() / ref_z.float().norm()
                ).item(),
            }
        )
        saved.append(ids.detach().clone())

    choices = saved[0].clone()
    base, alt = block.ffn.router, other.ffn.router
    x, dy = batches[0].detach().clone().requires_grad_(), gradients[0].clone()
    try:
        block.ffn.router = FixedAssignments(base, choices)
        other.ffn.router = FixedAssignments(alt, choices)
        arms = [
            capture(mod, x, tables, dy, True, round_residual=True)
            for mod in (fixed, Bound(block, plan))
        ]
        for i, (batch, grad, ids) in enumerate(
            zip(batches, gradients, saved, strict=True)
        ):
            with torch.no_grad():
                choices.copy_(ids)
                x.copy_(batch)
                dy.copy_(grad)
            for graph, values, step in arms:
                graph.replay()
                fresh = step()
                if max(metrics(names, fresh, values)["relative"]) > 0.01:
                    raise FloatingPointError("fixed route replay mismatch")
                del fresh
            result[i]["fixed"] = metrics(names, arms[0][1], arms[1][1])
            result[i]["ordinary"] = dynamic[i]
    finally:
        block.ffn.router, other.ffn.router = base, alt
    return result
