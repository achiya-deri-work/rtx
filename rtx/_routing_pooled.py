"""Per-sequence soft transport followed by a single balanced assignment pool."""

import itertools
import math

import torch
from torch import Tensor

from . import _routing_reference as reference
from ._routing_varlen import validate_cu


def _check(scores, cu, k, steps):
    validate_cu(scores, cu)
    n, e = scores.shape
    b = cu.numel() - 1
    if scores.dtype != torch.float32 or not scores.is_contiguous():
        raise ValueError("Expected contiguous FP32 log affinities")
    if not 1 <= k <= min(32, e) or e > 128 or steps < 1:
        raise ValueError("Pooled transport requires E<=128 and 1<=K<=min(E,32)")
    if b > 65535 or max(n * e, 2 * steps * (n + b * e)) >= 2**31:
        raise ValueError("Pooled transport exceeds native grid or index limits")


@torch.library.custom_op(
    "rtx_routing::pooled_transport", mutates_args=("buffers",), device_types="cuda"
)
def _execute(
    inputs: list[Tensor], buffers: list[Tensor], config: list[int], backward: bool
) -> None:
    from .routing import _validate_native_device
    from .runtime import load_kernel_symbol

    x, cu, sequence = inputs[:3]
    n, e = x.shape
    b = cu.numel() - 1
    k, steps, threads, groups = config
    _check(x, cu, k, steps)
    with torch.cuda.device(x.device):
        _validate_native_device(x.device.index)
        factory = load_kernel_symbol("routing_pooled", "compile_pooled")
        rows, columns = factory(n, b, e, k, steps, threads, groups, backward)
        src = x.view(-1)
        if backward:
            history, scores = inputs[3:]
            tmp, dx, unused = buffers
            for i in reversed(range(steps)):
                columns(src, unused, unused, history, tmp, scores, cu, i)
                rows(tmp, unused, scores, history, dx, i, sequence)
                src = dx
        else:
            out, prob, history, row, col = buffers
            for i in range(steps):
                rows(src, col, row, history, out, i, sequence)
                columns(src, row, col, history, out, prob, cu, i)


@_execute.register_fake
def _fake(inputs, buffers, config, backward):
    pass


class _Segmented(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, cu, sequence, k, steps, fwd, bwd):
        n, e = scores.shape
        columns = (cu.numel() - 1) * e
        out = scores.new_empty(n * e)
        prob = torch.empty_like(out)
        history = scores.new_empty(2 * steps * (n + columns))
        _execute(
            [scores, cu, sequence],
            [out, prob, history, scores.new_empty(n), scores.new_zeros(columns)],
            [k, steps, *fwd],
            False,
        )
        ctx.save_for_backward(cu, sequence, history, scores.view(-1))
        ctx.config = (k, steps, *bwd)
        prob = prob.view_as(scores)
        ctx.mark_non_differentiable(prob)
        return out.view_as(scores), prob

    @staticmethod
    def backward(ctx, grad, _):
        dx = grad.new_empty(grad.numel())
        _execute(
            [grad.contiguous(), *ctx.saved_tensors],
            [torch.empty_like(dx), dx, grad.new_empty(1)],
            list(ctx.config),
            True,
        )
        return dx.view_as(grad), None, None, None, None, None, None


def segmented_transport(scores, cu, k, steps, config):
    """No logical padding in Sinkhorn, even for fractional per-sample column mass."""
    _check(scores, cu, k, steps)
    n = scores.shape[0]
    valid = (cu[0] == 0) & (cu[-1] == n) & (cu[1:] >= cu[:-1]).all()
    torch._assert_async(valid, "Invalid pooled cu_seqlens")
    sequence = torch.searchsorted(
        cu[1:],
        torch.arange(n, device=scores.device, dtype=torch.int32),
        right=True,
        out_int32=True,
    )
    return _Segmented.apply(
        scores,
        cu,
        sequence,
        k,
        steps,
        (config.forward.threads, config.forward.column_groups),
        (config.backward.threads, config.backward.column_groups),
    )


def reference_transport(scores, cu, k, steps):
    from ._routing_sequence import reference_transport as fixed

    validate_cu(scores, cu)
    offsets = cu.tolist()
    if (
        offsets[0]
        or offsets[-1] != len(scores)
        or any(a > b for a, b in itertools.pairwise(offsets))
    ):
        raise ValueError("Invalid pooled cu_seqlens")
    return torch.cat(
        [
            fixed(scores[a:b], b - a, k, steps)
            for a, b in itertools.pairwise(offsets)
            if a < b
        ]
    )


def transport(router, x, cu):
    n = x.shape[0]
    k, e = router.top_k, router.num_experts
    extra = reference.padded_token_count(n, e, k) - n
    if extra and router.padding == "error":
        raise ValueError("Pooled token count*K is not divisible by E")
    scores = router.log_affinities(x).contiguous()
    token = prob = None
    if x.is_cuda and router.backend != "torch":
        key = (x.device.index, n, cu.numel()-1, torch.is_grad_enabled() and scores.requires_grad)
        config = router._pooled_plans.get(key, router.config)
        logp, prob = segmented_transport(scores, cu, k, router.sinkhorn_iterations, config)
        token = tuple(router.config.to_token())
    else:
        logp = reference_transport(scores, cu, k, router.sinkhorn_iterations)
    if extra:
        # One neutral tail only in the hard solve. Metadata masks its weights
        # and excludes those assignments from the real-token inverse map.
        uniform = k / e
        logp = torch.nn.functional.pad(logp, (0, 0, 0, extra), value=math.log(uniform))
        if prob is not None:
            prob = torch.nn.functional.pad(prob, (0, 0, 0, extra), value=uniform)
    return logp, token, prob
