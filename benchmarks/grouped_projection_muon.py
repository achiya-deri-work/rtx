"""Batch the five Torch Muon iterations on the D512 training study's logical matrices.

Opt-in benchmark adapter. Each step re-reads the current grad and momentum
objects, including after a state restore. The scalar norm reductions and the
first tall Gram are kept in Torch's original order for update parity.
"""

from collections import defaultdict

import torch
from torch.optim._muon import _adjust_lr

from .train_eden_projection import HiddenMuon


def orthogonalize(direction, group):
    tall = direction.shape[1] > direction.shape[2]
    x = direction.bfloat16()
    if tall:
        x = x.mT
    norms = torch.stack([v.norm() for v in x.unbind()])
    x.div_(norms.clamp_min_(group["eps"])[:, None, None])
    a, b, c = group["ns_coefficients"]
    for i in range(group["ns_steps"]):
        if tall and i == 0:
            # For a transposed 1280x512 matrix the first strided bmm
            # accumulates differently. Later baddbmm results are row-major.
            gram = torch.stack([v @ v.mT for v in x.unbind()])
        else:
            gram = torch.bmm(x, x.mT)
        delta = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, delta, x, beta=a)
    return x.mT if tall else x


@torch.no_grad()
def grouped_update(opt):
    if type(opt) is not torch.optim.Muon:
        raise ValueError("Expected Torch Muon")
    if any(
        "momentum_buffer" not in opt.state[p]
        for g in opt.param_groups
        for p in g["params"]
    ):
        # Let Torch own lazy state creation, including its first momentum update.
        opt.step()
        return
    for group in opt.param_groups:
        buckets = defaultdict(list)
        for w in group["params"]:
            if (
                w.grad is None
                or not w.is_contiguous()
                or w.ndim != 2
                or w.dtype != torch.float32
            ):
                raise ValueError("Expected all logical FP32 matrix gradients")
            buckets[w.shape].append(w)
        for shape, weights in buckets.items():
            grads = [w.grad for w in weights]
            moments = [opt.state[w]["momentum_buffer"] for w in weights]
            mu = group["momentum"]
            torch._foreach_lerp_(moments, grads, 1 - mu)
            values = (
                torch._foreach_lerp(grads, moments, mu)
                if group["nesterov"]
                else moments
            )
            direction = orthogonalize(torch.stack(values), group)
            lr = group["lr"]
            torch._foreach_mul_(weights, 1 - lr * group["weight_decay"])
            torch._foreach_add_(
                weights,
                direction.unbind(),
                alpha=-_adjust_lr(lr, group["adjust_lr_fn"], shape),
            )


class GroupedHiddenMuon(HiddenMuon):
    def step(self):
        if self.banks:
            raise ValueError("Dense D512 benchmark only")
        for master, views in self.slices:
            for v, g in zip(views, master.grad.chunk(len(views)), strict=True):
                v.grad = g.detach()
        grouped_update(self.muon)
        self.adam.step()
