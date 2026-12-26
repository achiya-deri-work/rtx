"""Batch per-head norm launches and use homogeneous FP32 foreach additions."""

from collections import defaultdict

import torch
from torch.optim._muon import _adjust_lr


def orthogonalize(direction, group, *, fast_norm):
    tall = direction.shape[1] > direction.shape[2]
    x = direction.bfloat16()
    if tall:
        x = x.mT
    if fast_norm and x.shape[1] == 64:
        norms = torch.linalg.vector_norm(x, dim=(-2, -1))
    else:
        norms = torch.stack([v.norm() for v in x.unbind()])
    x.div_(norms.clamp_min_(group["eps"])[:, None, None])
    a, b, c = group["ns_coefficients"]
    for i in range(group["ns_steps"]):
        gram = (
            torch.stack([v @ v.mT for v in x.unbind()])
            if tall and i == 0
            else torch.bmm(x, x.mT)
        )
        delta = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, delta, x, beta=a)
    return x.mT if tall else x


@torch.no_grad()
def update(opt, *, fast_norm):
    if any(
        "momentum_buffer" not in opt.state[p]
        for g in opt.param_groups
        for p in g["params"]
    ):
        opt.step()
        return
    for group in opt.param_groups:
        buckets = defaultdict(list)
        for p in group["params"]:
            if p.grad is None or p.dtype != torch.float32 or not p.is_contiguous():
                raise ValueError("Expected dense logical FP32 Muon matrices")
            buckets[p.shape].append(p)
        for shape, weights in buckets.items():
            gs = [w.grad for w in weights]
            ms = [opt.state[w]["momentum_buffer"] for w in weights]
            mu = group["momentum"]
            torch._foreach_lerp_(ms, gs, 1 - mu)
            x = torch._foreach_lerp(gs, ms, mu) if group["nesterov"] else ms
            u = orthogonalize(torch.stack(x), group, fast_norm=fast_norm)
            lr = group["lr"]
            torch._foreach_mul_(weights, 1 - lr * group["weight_decay"])
            torch._foreach_add_(
                weights,
                (u.float().contiguous() if shape[0] == 64 else u).unbind(),
                alpha=-_adjust_lr(lr, group["adjust_lr_fn"], shape),
            )


def step(opt, *, fast_norm):
    if opt.banks:
        raise ValueError("Expected dense model")
    for master, views in opt.slices:
        for v, g in zip(views, master.grad.chunk(len(views)), strict=True):
            v.grad = g.detach()
    update(opt.muon, fast_norm=fast_norm)
    opt.adam.step()
