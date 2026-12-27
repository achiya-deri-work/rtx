"""Experimental fixed-length transport, with exact QB quotas over whole sequences."""

import math

import torch

from . import _routing_reference as reference
from . import _routing_varlen as packed
from ._routing_metadata import routing_metadata
from .routing import BalancedRouting, _byte_columns


@torch.library.custom_op("rtx_routing::fixed_qb_rows", mutates_args=(), device_types="cuda")
def qb_rows(matrix: torch.Tensor, prices: torch.Tensor, rank: int,
            threads: int) -> torch.Tensor:
    """Compute the row cutoff on priced scores and subtract it from unpriced scores."""
    from .runtime import load_kernel_symbol

    n, e = matrix.shape
    groups = prices.shape[0]
    if (not groups or n % groups or prices.shape != (groups, e)
            or matrix.device != prices.device or n * e >= 2**31
            or any(t.dtype != torch.float32 or not t.is_contiguous() for t in (matrix, prices))):
        raise ValueError("Expected contiguous FP32 scores and prices for equal pools")
    with torch.cuda.device(matrix.device):
        factory = load_kernel_symbol("routing_selection", "compile_warp_quantile")
        fn = factory(n, e, rank, threads, n // groups)
        out = torch.empty_like(matrix)
        fn((matrix.view(-1), prices.view(-1)), out.view(-1))
    return out


@qb_rows.register_fake
def _qb_rows_fake(matrix, prices, rank, threads):
    return torch.empty_like(matrix)


def group_size(length, experts, top_k):
    """Smallest positive g for which g * length * top_k is divisible by experts."""
    if length <= 0 or not 1 <= top_k <= experts:
        raise ValueError("Invalid sequence routing geometry")
    return experts // math.gcd(experts, length * top_k)


def reference_transport(scores, length, top_k, steps):
    x = scores.view(-1, length, scores.shape[-1])
    col = 0.0
    for _ in range(steps):
        row = math.log(top_k) - torch.logsumexp(x + col, dim=2, keepdim=True)
        col = math.log(length * top_k / x.shape[-1]) - torch.logsumexp(
            x + row, dim=1, keepdim=True
        )
    return (x + row + col).view_as(scores)


@torch.compiler.assume_constant_result
def _layout(n, length, e, k, steps, token):
    # Known equal lengths allow exact-sized workspaces and identity row maps.
    # Do not run the ordinary packed prefix pass, which would insert dummies.
    key = packed.layout(n, n // length, e, k, steps, token, True)
    if any(key[14:16]) or key[17]:
        raise ValueError("Sequence transport requires unsharded staged columns")
    return (*key[:4], n, n * k // e, *key[6:])


def _cacheable(key, length):
    # Static column CTAs cannot straddle two sequences. Bound register use.
    return key[13] and all(
        key[2] % groups == 0 and length % (threads // groups) == 0
        and length // (threads // groups) <= 32
        for threads, _, groups in key[7:9]
    )


@torch.library.custom_op("rtx_routing::fixed_transport", mutates_args=("buffers",), device_types="cuda")
def _fixed_transport(inputs: list[torch.Tensor], buffers: list[torch.Tensor],
                     config: list[int], backward: bool, factors: bool = False) -> None:
    from .routing import _validate_native_device
    from .runtime import load_kernel_symbol

    key = packed._decode_config(tuple(config))
    n, pools, e, k, _, _, steps = key[:7]
    length = n // pools
    threads, _, groups = key[8 if backward else 7]
    x = inputs[0]
    with torch.cuda.device(x.device):
        _validate_native_device(x.device.index)
        factory = load_kernel_symbol("routing_sequence", "compile_fixed")
        rows, columns = factory(n, e, k, length, steps, threads, groups, backward, factors=factors)
        if backward:
            history = inputs[1]
            a, z, unused = buffers
            for i in reversed(range(steps)):
                columns(x, unused, unused, history, a, inputs[2] if factors else x, i)
                rows(a, unused, inputs[2] if factors else unused, history, z, i)
                x = z
        else:
            out, history, row, col, prob = buffers
            for i in range(steps):
                rows(x, col, row, history, out, i)
                columns(x, row, col, history, out, prob, i)


@_fixed_transport.register_fake
def _fixed_fake(inputs, buffers, config, backward, factors=False):
    pass


class _Transport(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, length, k, steps, token, factors=False):
        n, e = scores.shape
        key = _layout(n, length, e, k, steps, token)
        dev = scores.device
        ctx.key = key
        ctx.fixed = _cacheable(key, length)
        if ctx.fixed:
            out, prob = torch.empty_like(scores), torch.empty_like(scores)
            # Each iteration stores [row norm, row shift, col norm, col shift].
            # Saving both avoids undoing a rounded FP32 subtraction.
            size = n + key[1] * e if factors else n * e
            history = scores.new_empty(2 * steps * size)
            ctx.factors = factors
            _fixed_transport(
                [scores.view(-1)],
                [out.view(-1), history, scores.new_empty(n),
                 scores.new_zeros(key[1] * e), prob.view(-1)],
                packed._flat(key), False, factors,
            )
            if factors:
                ctx.save_for_backward(history, scores.view(-1))
            else:
                ctx.save_for_backward(history)
            ctx.mark_non_differentiable(prob)
            return out, prob
        rowmap = torch.arange(n, device=dev, dtype=torch.int32)
        sequence = rowmap.long() // length
        boundaries = torch.arange(n // length + 1, device=dev, dtype=torch.int32) * length
        out = torch.empty_like(scores)
        prob = torch.empty_like(scores)
        history = scores.new_empty(2 * steps * n * e)
        row = scores.new_empty(max(n, key[1] * e))
        packed.sinkhorn_execute(
            [scores.view(-1), boundaries, sequence, rowmap],
            [out.view(-1), history, row, torch.empty_like(row), prob.view(-1)],
            packed._flat(key), False,
        )
        ctx.save_for_backward(history, boundaries, sequence, rowmap)
        ctx.mark_non_differentiable(prob)
        return out, prob

    @staticmethod
    def backward(ctx, grad, _):
        if ctx.fixed:
            x = grad.contiguous().view(-1)
            dx = torch.empty_like(x)
            _fixed_transport([x, *ctx.saved_tensors], [torch.empty_like(x), dx, x.new_empty(1)],
                             packed._flat(ctx.key), True, ctx.factors)
            return (dx.view_as(grad),) + (None,) * (len(ctx.needs_input_grad) - 1)
        dx = packed.transport_backward(grad, *ctx.saved_tensors, ctx.key)
        return (dx,) + (None,) * (len(ctx.needs_input_grad) - 1)


def pooled_route(router, x, length, *, assigner=None, affinity=None, sinkhorn_history="full"):
    """Independent fixed-length Sinkhorn, one flat QB/repair across real tokens.

    The batch must admit integer loads. Individual samples may have fractional
    target mass. No dummy rows participate in any sample's normalization.
    With sinkhorn_history="factors", fixed CuTe kernels save the original
    scores and FP32 norms and shifts. Other schedules keep their usual saves.
    """
    if sinkhorn_history not in ("factors", "full"):
        raise ValueError("Expected sinkhorn_history=full or factors")
    n, e, k = x.shape[0], router.num_experts, router.top_k
    if type(length) is not int or length <= 0 or not n or n % length:
        raise ValueError("Expected complete fixed-length samples")
    if n * k % e:
        raise ValueError("Expected integral expert capacity across the pool")
    scores = (router.log_affinities(x) if affinity is None else affinity(router, x)).contiguous()
    if not scores.is_cuda or router.backend == "torch":
        logp = reference_transport(scores, length, k, router.sinkhorn_iterations)
        return router._assign_pool(logp, None, n)
    if router.autotune != "off":
        raise ValueError("Sample Sinkhorn requires an explicit routing schedule")
    token = tuple(router.config.to_token())
    logp, prob = _Transport.apply(scores, length, k, router.sinkhorn_iterations, token,
                                  sinkhorn_history == "factors")
    return router._assign_pool(logp, token, n, prob, assigner=assigner)


def route(router, x, length):
    """Keep the full expert GEMM and perform independent hard repair per group."""
    n, e, k = x.shape[0], router.num_experts, router.top_k
    rows = group_size(length, e, k) * length
    if n % rows:
        raise ValueError("Expected a whole number of integral sequence groups")
    steps = router.sinkhorn_iterations
    scores = router.log_affinities(x).contiguous()
    if not scores.is_cuda or router.backend == "torch":
        logp = reference_transport(scores, length, k, steps)
        ids = torch.cat([
            reference.balanced_dual_price(
                block, top_k=k, iterations=router.dual_iterations,
                repair_rounds=router.repair_rounds,
            )
            for block in logp.detach().exp().split(rows)
        ])
        return BalancedRouting(*reference.routing_metadata(logp, ids, num_real_tokens=n))

    config = router.config
    token = tuple(config.to_token())
    logp, prob = _Transport.apply(scores, length, k, steps, token)
    torch._assert_async(torch.isfinite(logp).all(), "Nonfinite sequence transport")
    groups = n // rows
    key = _layout(n, rows, e, k, steps, token)
    boundaries = torch.arange(groups + 1, device=x.device, dtype=torch.int32) * rows
    index = torch.arange(n, device=x.device)
    ids = torch.empty((n, k), device=x.device, dtype=torch.int64)
    status = torch.empty(2 * groups * e, device=x.device, dtype=torch.int64)
    wide = config.qb_backend == "native_warp_wide" and _byte_columns(rows, e)
    packed.hard_execute(
        [prob, boundaries, index // rows, index % rows], ids, status,
        packed._flat(key), router.dual_iterations, router.repair_rounds, list(token),
        id(router), rows if wide else 0,
    )
    torch._assert_async(
        (status[:groups*e] == rows * k // e).all(), "Sequence group repair exhausted"
    )
    return BalancedRouting(*routing_metadata(
        logp, ids, num_real_tokens=n, threads=config.metadata_threads
    ))


@torch.library.custom_op("rtx_routing::segmented_qb", mutates_args=(), device_types="cuda")
def segmented_qb(matrix: torch.Tensor, prices: torch.Tensor, cu: torch.Tensor,
                 sequence: torch.Tensor, rank: int, threads: int) -> torch.Tensor:
    """Use the fixed selector's exact FP32 order statistics on irregular pools."""
    from .runtime import load_kernel_symbol

    n, e = matrix.shape
    b = prices.size(0)
    if (prices.shape != (b, e) or cu.shape != (b+1,) or sequence.shape != (n,)
            or prices.dtype != matrix.dtype or matrix.dtype != torch.float32
            or cu.dtype != torch.int32 or sequence.dtype != torch.int64
            or any(t.device != matrix.device or not t.is_contiguous()
                   for t in (matrix, prices, cu, sequence))):
        raise ValueError("Invalid packed QB state")
    with torch.cuda.device(matrix.device):
        rows = load_kernel_symbol("routing_selection", "compile_warp_quantile")
        columns = load_kernel_symbol("routing_selection", "compile_segmented_byte")
        row_op = rows(n, e, rank, threads, pools=b)
        col_op = columns(n, e, rank, b)
        margins = torch.empty_like(matrix)
        out = torch.empty_like(prices)
        row_op((matrix.view(-1), prices.view(-1), sequence), margins.view(-1))
        col_op((margins.view(-1), cu, sequence), out.view(-1))
        return out


@segmented_qb.register_fake
def _segmented_qb_fake(matrix, prices, cu, sequence, rank, threads):
    return torch.empty_like(prices)


@torch.library.custom_op("rtx_routing::segmented_repair_four", mutates_args=(), device_types="cuda")
def segmented_repair_four(scores: torch.Tensor, tie: torch.Tensor, current: torch.Tensor,
                          deficit: torch.Tensor, sequence: torch.Tensor, local: torch.Tensor,
                          cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Early repair with packed group IDs, local ties and an inactive workspace tail."""
    from .runtime import load_kernel_symbol

    n, e = scores.shape
    if (not 32 < e <= 64 or scores.dtype != torch.float32 or tie.shape != scores.shape
            or tie.dtype != scores.dtype or current.shape != (n, 4) or cu.ndim != 1
            or cu.dtype != torch.int32 or deficit.shape != ((cu.numel()-1)*e,)
            or sequence.shape != (n,) or local.shape != (n,)
            or any(t.dtype != torch.int64 for t in (current, deficit, sequence, local))
            or any(t.device != scores.device or not t.is_contiguous()
                   for t in (scores, tie, current, deficit, sequence, local, cu))):
        raise ValueError("Invalid packed four-way repair state")
    with torch.cuda.device(scores.device):
        values = scores.new_empty((n, 4))
        ids = torch.empty_like(current)
        fn = load_kernel_symbol("routing_topk", "compile_repair_four")(segmented=True)
        fn(tuple(t.view(-1) for t in (scores, tie, current, deficit, sequence, local, cu)),
           values.view(-1), ids.view(-1), n, e, 16)
        return ids, values


@segmented_repair_four.register_fake
def _segmented_repair_fake(scores, tie, current, deficit, sequence, local, cu):
    return torch.empty_like(current), scores.new_empty(current.shape)
