"""Opt-in four-pool hard routing for fixed 512-token bidirectional training.

Price steps affect only the detached assignment. An optional pre-sigmoid
bias offset changes the learned gates and their gradients.
"""

import torch

from . import _routing_hard as hard
from ._managed import guard_submission
from ._routing_reference import assignment_loads
from .runtime import load_kernel_symbol


@torch.library.custom_op(
    "rtx_experimental::repair_max", mutates_args=(), device_types="cuda"
)
def select(
    scores: torch.Tensor,
    tie: torch.Tensor,
    current: torch.Tensor,
    loads: torch.Tensor,
    threads: int,
    skip: bool,
    fast: bool,
    bonus: int = 0,
    phase: torch.Tensor | None = None,
    after: int = 0,
    amp: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, e = scores.shape
    if amp and (
        phase is None
        or phase.numel() != 1
        or phase.dtype != torch.int64
        or phase.device != scores.device
        or not 0 <= after <= 16
        or not 0 < amp <= 1000000
    ):
        raise ValueError("Invalid repair perturbation")
    tensors = (scores, tie, current, loads, phase if amp else loads)
    pools = loads.numel() // e if e else 0
    if not (
        (e in (32, 64, 128) or (e == 100 and pools == 1))
        and 0 <= bonus <= 32
        and threads in (64, 128, 256)
        and 0 < n
        and n * e < 2**31
        and n % (threads // 32) == 0
        and n * 4 % e == 0
        and all(t.is_contiguous() and t.device == scores.device for t in tensors)
        and tie.shape == (n, e)
        and current.shape == (n, 4)
        and pools >= 1
        and loads.shape == (pools * e,)
        and n % (pools * e // 4) == 0
        and scores.dtype == tie.dtype == torch.float32
        and current.dtype == loads.dtype == torch.int64
    ):
        raise ValueError("Expected aligned, complete groups of pooled routing rows")
    ids, values = _fake_max(scores, tie, current, loads, threads, skip, fast)
    with torch.cuda.device(scores.device):
        compile_max = load_kernel_symbol("routing_parallel", "compile_max")
        fn = compile_max(
            e, threads, skip, fast, pools, scores.device.index, bonus, after, amp
        )
        fn(tuple(t.view(-1) for t in tensors), values.view(-1), ids.view(-1), n, e, 16)
    return ids, values


@select.register_fake
def _fake_max(
    scores,
    tie,
    current,
    loads,
    threads,
    skip,
    fast,
    bonus=0,
    phase=None,
    after=0,
    amp=0,
):
    return torch.empty_like(current), scores.new_empty(current.shape)


def _prefill_geometry(n, e, pools):
    # The trained E128 pool is 16 samples of length 512. Short batches
    # form one real-token pool. Never pad the Sinkhorn or the quota solve.
    return (
        e == 128
        and n in (512, 1024, 2048, 4096, 8192, 16384)
        and pools == max(1, n // 8192)
    )


@torch.library.custom_op(
    "rtx_experimental::parallel_prices", mutates_args=(), device_types="cuda"
)
def prices(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    n, e = x.shape
    b = p.shape[0]
    if not (
        e in (32, 128)
        and ((n == 256 * e and 1 < b <= 32) or _prefill_geometry(n, e, b))
        and n % b == 0
        and b * e <= 4096
        and n // b >= 512
        and p.shape == (b, e)
        and x.dtype == p.dtype == torch.float32
        and x.is_contiguous()
        and p.is_contiguous()
        and x.device == p.device
    ):
        raise ValueError("Expected equal E32/E128 training pools")
    with torch.cuda.device(x.device):
        compile_prices = load_kernel_symbol("routing_parallel", "compile_prices")
        fn = compile_prices(n, e, b, x.device.index)
        out = torch.empty_like(p)
        fn(x.flatten(), p.flatten(), torch.empty_like(x).flatten(), out.flatten())
    return out


@prices.register_fake
def _fake_prices(x, p):
    return torch.empty_like(p)


def _build(
    x,
    b,
    *,
    factory=None,
    stages=None,
    steps=5,
    relax=1.0,
    bonus=0,
    bins=None,
    jitter=0.0,
    after=0,
):
    n, e = x.shape
    config = {
        "qb_backend": "native_warp_fused",
        "qb_threads": 256,
        "quota_cache_items": 4,
        "quota_threads": 256,
        "quota_early_exit": True,
        "wide_repair": True,
        "narrow_repair": True,
    }
    if not _prefill_geometry(n, e, b) and (
        e not in (32, 128) or n != 256 * e or not 2 <= b <= 32 or n % b or n // b < 512
    ):
        raise ValueError("Unsupported pool geometry")
    stride = (2048 // b if e == 32 else 0) if bins is None else bins
    rows = n // b
    cap = rows * 4 // e

    def init(value):
        tie = bounded_tie(rows, e, device=value.device, magnitude=1e-7)
        matrix = (value.view(b, rows, e) + tie).view(n, e)
        p = value.new_zeros(b, e)
        for r in range(steps):
            nxt = prices(matrix, p)
            p = p + relax * (nxt - p) if relax != 1 and 0 < r < steps - 1 else nxt
        _, choice = hard._select_row(
            (matrix.view(b, rows, e) - p[:, None, :]).view(n, e), 4, True
        )
        ids = choice + torch.arange(n, device=value.device)[:, None] // rows * e
        return ids, assignment_loads(ids, b * e)

    def step(value, tie, current, loads, phase, token, early):
        over = (loads - cap).clamp_min(0)
        under = (cap - loads).clamp_min(0)
        within = current % e
        base = token // rows * e
        if early:
            targets, v = select(
                value,
                tie,
                current,
                loads,
                256,
                True,
                True,
                bonus,
                phase if after else None,
                after,
                round(jitter * 1e6) if after else 0,
            )
        else:
            held = torch.zeros_like(value, dtype=torch.bool).scatter(1, within, True)
            eligible = (under.view(b, 1, e) > 0) & ~held.view(b, rows, e)
            z = (value.view(b, rows, e) + tie[:rows]).masked_fill(~eligible, -torch.inf)
            pv, pt = hard._select_row(z.view(n, e), 16, True)
            targets, v = hard._repair_targets(
                pv, pt, token.flatten() % rows, phase, 4, "late", True
            )
        sv, slots = (
            value.gather(1, within)
            .masked_fill(over[current] <= 0, torch.inf)
            .sort(dim=1, stable=True)
        )
        src = current.gather(1, slots)
        return hard.quota_apply(
            src.flatten(),
            (targets + base).flatten(),
            (v - sv).flatten(),
            over,
            under,
            slots,
            loads,
            phase,
            True,
            4,
            256,
            True,
            stride,
        )

    def compile_stage(early):
        def fn(*args):
            return step(*args, early)

        return hard._compile_body(
            fn,
            (
                x,
                torch.empty_like(x),
                x.new_empty((n, 4), dtype=torch.long),
                x.new_empty(b * e, dtype=torch.long),
                x.new_zeros((), dtype=torch.long),
                torch.arange(n, device=x.device)[:, None],
            ),
        )

    if stages is None:
        stages = hard._CompiledStages(
            hard._compile_body(init, (x,)), compile_stage(False), compile_stage(True)
        )
    if factory is None:
        factory = hard.HardRoutingPlan
    result = factory(
        x, 4, steps, 64, stages=stages, pools=b, bin_stride=stride, **config
    )
    if jitter and not after:
        # Only the repair target priority changes. Never perturb the gate logits.
        result.tie.mul_(jitter / 1e-6)
    return result


def bounded_tie(tokens, experts, *, device, magnitude):
    """Equivalent tie hash with signed 32-bit intermediates through 64K rows."""
    if tokens > 65536 or experts > 128:
        raise ValueError("Study is restricted to at most 64K rows and E128")
    mod = 104729
    t = torch.arange(tokens, device=device, dtype=torch.int64)[:, None]
    e = torch.arange(experts, device=device, dtype=torch.int64)[None, :]
    # 90501 = -14228 (mod 104729). This avoids 90501*23729 > INT_MAX.
    token = mod - (t * 14228) % mod
    cross = ((t * 22774) % mod * e) % mod
    return ((token + e * 12345 + cross) % mod).float() * (magnitude / mod)


def _four_pools(scores, steps=3):
    return _build(
        scores, 4, steps=steps, bins=2048, jitter=0.1 if scores.shape[1] == 32 else 0.05
    )


def _one_price(scores, *, stages=None):
    n, e = scores.shape
    pools = max(1, n // 8192)
    if e == 128:
        return _build(
            scores, pools, steps=1, bins=min(2048, n // 4), jitter=0.05, stages=stages
        )
    return _four_pools(scores, 1)


@torch.library.custom_op(
    "rtx_experimental::parallel_qb_into", mutates_args=("out",), device_types="cuda"
)
@guard_submission
def _into(
    scores: torch.Tensor, out: torch.Tensor, owner: int, price_steps: int = 3
) -> None:
    if price_steps not in (1, 3):
        raise ValueError("Expected one or three price updates")
    n, e = scores.shape
    pools = max(1, n // 8192)
    prefill = price_steps == 1 and _prefill_geometry(n, e, pools)
    if not prefill and scores.shape not in ((32768, 128), (8192, 32)):
        raise ValueError("Expected E128 at 32K, E32 at 8K or E128 prefill")
    with torch.cuda.device(scores.device):
        plan = hard._get_plan(
            scores,
            4,
            price_steps,
            64,
            True,
            owner,
            qb_backend="native_warp_fused",
            qb_threads=256,
            quota_cache_items=4,
            quota_threads=256,
            quota_early_exit=True,
            pool_builder=_four_pools if price_steps == 3 else _one_price,
            share_pool_stages=e == 128 and price_steps == 1,
        )
        plan.launch_into(scores, out)
        torch._assert_async(
            (plan.loads == (n * 4 // (pools * e) if prefill else 256)).all(),
            "Parallel repair exhausted its budget",
        )
        out.bitwise_and_(scores.shape[1] - 1)


@_into.register_fake
def _fake_into(scores, out, owner, price_steps=3):
    pass


def _assign(scores, owner, price_steps=3):
    out = scores.new_empty((scores.shape[0], 4), dtype=torch.int64)
    _into(scores, out, owner, price_steps)
    return out


def _shifted_affinity(router, x):
    from ._routing_affinity import log_sigmoid_row_broadcast
    from ._routing_reference import sigmoid_router_log_affinities

    inputs = router._affinity_inputs(x)
    with torch.autocast(device_type=x.device.type, enabled=False):
        return sigmoid_router_log_affinities(
            *inputs[:-1],
            inputs[-1] - 2.0,
            rms_epsilon=router.rms_epsilon,
            precision=router.affinity_precision,
            _affine=log_sigmoid_row_broadcast,
        )


def route(router, x: torch.Tensor, *, price_steps: int = 3, bias_offset: float = 0.0):
    """Return BalancedRouting for flattened contiguous groups of 512-token samples.

    Requires a fixed CUDA BalancedRouter with top four and five Sinkhorn steps.
    Choose one or three hard price updates before exact repair. With the
    bf16_fp32 affinity policy, bias_offset=-2.0 shifts the trainable bias
    before log-sigmoid on every call. Keep that option when restoring weights.
    Warm up on the target stream before manual CUDA graph capture.
    """
    from ._routing_sequence import pooled_route

    if (
        x.ndim != 2
        or x.shape[1] != router.d_model
        or not x.is_cuda
        or (x.shape[0], router.num_experts) not in ((8192, 32), (32768, 128))
        or router.backend == "torch"
        or router.autotune != "off"
        or router.top_k != 4
        or router.sinkhorn_iterations != 5
        or router.repair_rounds != 64
    ):
        raise ValueError(
            "Expected a fixed CUDA E32 or E128 top-four router and flat 16 or 64 by 512 samples"
        )
    if type(price_steps) is not int or price_steps not in (1, 3):
        raise ValueError("Expected one or three price updates")
    if type(bias_offset) not in (float, int) or bias_offset not in (0.0, -2.0):
        raise ValueError("Expected a bias offset of zero or -2")
    if bias_offset and router.affinity_precision != "bf16_fp32":
        raise ValueError("Shifted gates require bf16_fp32 router affinity")

    def assign(scores, owner):
        return _assign(scores, owner, price_steps)

    return pooled_route(
        router,
        x,
        512,
        assigner=assign,
        affinity=_shifted_affinity if bias_offset else None,
    )
