"""Reference hard-label loss for measuring cancellation in the byte MLM head."""

import torch
from torch import Tensor


def stable_cross_entropy(
    logits: Tensor, labels: Tensor, *, ignore_index: int = -100, reduction: str = "mean"
) -> Tensor:
    """Unweighted cross entropy for finite [tokens, classes] logits and integer targets.

    When the target wins, differentiate log1p(sum(exp(other - target))).
    The target receives the negative sum of the other probabilities directly.
    Retain the usual max shift on misses, where the target probability is at
    most one half. No custom backward or change to the objective is needed.
    """
    if logits.ndim != 2 or labels.shape != logits.shape[:1]:
        raise ValueError("Expected [tokens, classes] logits and [tokens] labels")
    x = logits.float() if logits.dtype in (torch.bfloat16, torch.float16) else logits
    ignored = labels == ignore_index
    index = labels.masked_fill(ignored, 0).unsqueeze(1)
    target = x.gather(1, index)
    peak = x.detach().amax(1, keepdim=True)
    wins = target == peak
    # Keep the winning target attached so its gradient flows through every gap.
    anchor = torch.where(wins, target, peak)
    others = x.scatter(1, index, -torch.inf)
    tail = (others - anchor).exp().sum(1, keepdim=True)
    gap = peak - target
    loss = torch.where(wins, tail.log1p(), gap + (tail + (-gap).exp()).log())
    loss = loss.squeeze(1).masked_fill(ignored, 0)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction != "mean":
        raise ValueError("Expected mean, sum or none")
    return loss.sum() / (~ignored).sum()
