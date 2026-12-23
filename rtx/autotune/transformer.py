"""Explicit, depth-budgeted preflight for repeated pre-norm training blocks."""

import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn

from ..kernels.mxfp8 import MXFP8Problem
from ..mlp import MXFP8MLP, MXFP8MLPConfig, mxfp8_mlp
from ..moe import BalancedMoE, _dispatch_experts
from ..self_attention import MXFP8Attention, MXFP8AttentionPlan, _plan_key
from . import attention_plans
from .core import stable_id
from .effort import AutotunePolicy
from .legacy import default_cache_dir
from .mxfp8_attention import compare
from .winners import (
    load_runtime_winner,
    runtime_tuning_lock,
    runtime_winner_key,
    save_runtime_winner,
)


@dataclass(frozen=True)
class _FFN:
    recipe: str
    config: MXFP8MLPConfig | None = None
    warps: int = 4
    experts: str | None = None
    routing: str | None = None
    seed_shared: bool = False


def _layout(x, ffn, pre, mid):
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not x.requires_grad
        or torch.is_autocast_enabled("cuda")
        or not torch.is_grad_enabled()
    ):
        raise ValueError(
            "expected contiguous [tokens, width] BF16 training input requiring gradients outside autocast"
        )
    width = x.size(-1)
    for norm in (pre, mid):
        if (
            type(norm) is not nn.RMSNorm
            or norm.normalized_shape != (width,)
            or norm.weight is None
            or norm.weight.dtype != torch.float32
            or norm.eps is None
        ):
            raise ValueError("expected affine FP32 RMSNorm with explicit eps")
    if type(ffn) is MXFP8MLP:
        if (
            ffn.in_features != width
            or ffn.out_features != width
            or ffn.activation != "silu"
            or ffn.precision != "mxfp8"
            or ffn.backward_state != "recompute"
            or ffn._config is not None
            or ffn._bound_plans
            or ffn._shape_configs
        ):
            raise ValueError("expected an unpinned recompute MXFP8 SwiGLU")
        shape = (ffn.hidden_features,)
    elif type(ffn) is BalancedMoE and ffn.backend == "mxfp8" and ffn.d_model == width:
        shape = (
            ffn.expert_hidden_features,
            ffn.num_experts,
            ffn.top_k,
            ffn.num_shared_experts,
            ffn.shared_hidden_features,
        )
    else:
        raise ValueError("expected MXFP8MLP or MXFP8 BalancedMoE")
    return (tuple(x.shape), shape, pre.eps, mid.eps)


@dataclass(frozen=True)
class TransformerBlockPlan:
    """Callable training plan. Pass x, attention, FFN, both RMSNorms and packed attention keywords."""

    attention: MXFP8AttentionPlan
    _ffn: _FFN
    _layout: tuple
    depth: int
    extra_saved_bytes: int = 0

    @property
    def recipe(self) -> str:
        return self._ffn.recipe

    def __call__(
        self,
        x,
        attention,
        ffn,
        pre_norm,
        mid_norm,
        *,
        cu_seqlens,
        max_seqlen,
        sin=None,
        cos=None,
    ):
        if _layout(x, ffn, pre_norm, mid_norm) != self._layout:
            raise ValueError("block plan does not match the training layout")
        branch = attention(
            pre_norm(x.float()).bfloat16(),
            plan=self.attention,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sin=sin,
            cos=cos,
        )
        choice = self._ffn
        if choice.recipe == "fused":
            out, summed = mxfp8_mlp(
                branch,
                ffn.gate_up_weight,
                ffn.down_weight,
                config=choice.config,
                residual=x,
                norm_weight=mid_norm.weight,
                norm_eps=mid_norm.eps,
                norm_policy="checkpointed_fused",
                norm_warps=choice.warps,
            )
            return summed + out
        summed = x + branch
        z = mid_norm(summed.float()).bfloat16()
        if choice.experts is not None:
            route = (
                ffn.router(z)
                if choice.routing is None
                else ffn.router._flat(z, choice.routing)
            )
            routed = _dispatch_experts(
                z, ffn.gate_up.weight, ffn.down.weight, *route, choice.experts, True
            )
            return summed + ffn._with_shared(
                z, routed, z.shape, use_seed=choice.seed_shared
            )
        return summed + mxfp8_mlp(
            z,
            ffn.gate_up_weight,
            ffn.down_weight,
            config=choice.config,
            backward_state=choice.recipe,
        )


def _alternatives(key, root, winner, legal):
    metadata = {}
    restore = type(winner).from_dict
    if load_runtime_winner(key, restore, root=root, metadata_out=metadata) != winner:
        return []
    evidence = metadata.get("tuning_evidence")
    rows = evidence.get("block_candidates") if isinstance(evidence, dict) else None
    result = []
    for data in rows[:3] if isinstance(rows, list) else ():
        try:
            cfg = restore(data)
            if cfg != winner and cfg not in result and legal(cfg):
                result.append(cfg)
        except (TypeError, KeyError, ValueError, AttributeError):
            continue
    return result[:2]


def _saved_cost(tokens, hidden, depth):
    # E4M3 product and one E8M0 scale per 32 values, live until down dW.
    return tokens * ((hidden + 31) // 32) * 33 * depth


def _recipes(policy, cost):
    yield "recompute"
    if policy.allow_saved_mxfp8 and cost <= policy.max_extra_saved_bytes:
        yield "mxfp8"
    if policy.allow_residual_fusion:
        yield "fused"


def _dense_lookup(x, ffn, policy, root, state):
    from .. import _mlp_autotune as mlp
    from .._mlp_forward import _rejection
    from .._mlp_schedules import training_default
    from ..mlp import _config_key

    m, k = x.shape
    h = ffn.hidden_features
    initial = training_default(m, k, h, k, state == "mxfp8")
    key = mlp._mlp_runtime_winner_key(
        MXFP8Problem(m, 2 * h, k),
        k,
        "silu",
        True,
        initial.to_dict(),
        False,
        None,
        device=x.device,
        allow_bf16_dw=policy.allow_bf16_dw,
        backward_state=state,
        measurement_mode="outer_capture",
    )

    def legal(c):
        if _rejection(_config_key(c), m, 2 * h, k, k):
            return False
        for b, problem in (
            (c.gate_backward, MXFP8Problem(m, 2 * h, k)),
            (c.down_backward, MXFP8Problem(m, k, h)),
        ):
            if b is None or b.implementation_rejection(problem):
                return False
            if not policy.allow_bf16_dw and b.dw.backend == "cublas_bf16":
                return False
        return True

    winner = load_runtime_winner(
        key,
        MXFP8MLPConfig.from_dict,
        root=root,
        tuning_policy=policy,
        rejection=lambda c: None if legal(c) else "incompatible block MLP",
    )
    return initial, key, legal, winner


def _dense(x, inputs, ffn, mid, policy, root, cost, deadline, lookup=None):
    from .. import _mlp_autotune as mlp
    from .. import _rms_mlp as norm
    from ..mlp import _parse

    m, k = x.shape
    h = ffn.hidden_features
    gu, down = ffn.gate_up_weight, ffn.down_weight
    spec = mlp.deferred_spec(
        ffn.config,
        "mxfp8",
        "balanced",
        policy,
        root,
        measurement_mode="outer_capture",
        shape_default=True,
    )
    groups = []
    for state in _recipes(policy, cost):
        if state == "fused":
            if not norm.fused_eligible(norm._key(m, k, h, k, None), m, k):
                continue
            if (
                deadline is not None
                and time.monotonic() + policy.max_seconds > deadline
            ):
                continue
            others = []
            branch, _ = inputs()
            best = norm.tune_norm(
                branch,
                gu,
                down,
                mid.weight,
                mid.eps,
                "checkpointed_fused",
                x,
                None,
                json.loads(spec),
                shortlist=others,
            )
            groups.append([_FFN(state, c, w) for c, w in (best, *others)])
            continue
        initial, key, legal, winner = (
            lookup if state == "recompute" and lookup is not None
            else _dense_lookup(x, ffn, policy, root, state)
        )
        if winner is None:
            if (
                groups
                and deadline is not None
                and time.monotonic() + policy.max_seconds > deadline
            ):
                continue
            _, z = inputs()
            winner = _parse(
                mlp._select(z, gu, down, "silu", spec, True, backward_state=state)
            )
            if not legal(winner):
                raise ValueError("incompatible block MLP")
        others = _alternatives(key, root, winner, legal)
        if not others and initial != winner and legal(initial):
            others.append(initial)
        groups.append([_FFN(state, c) for c in (winner, *others)])
    # Try each storage policy before spending any budget on its runners-up.
    return [group[i] for i in range(3) for group in groups if i < len(group)]


def _expert_lookup(x, ffn, policy, root):
    from .._routing_reference import padded_token_count, uniform_capacity
    from ..moe import MXFP8MoEConfig, _parse_spec, _regular_expert_spec, _selection_spec
    from .moe import _contract, rejection

    spec = _regular_expert_spec(_selection_spec(ffn.config, "balanced", policy, root))
    # This block uses the regular, globally balanced router. Its metadata
    # shapes are determined before Sinkhorn, including any scheduled padding.
    e, k = ffn.num_experts, ffn.top_k
    n = padded_token_count(x.shape[0], e, k)
    if ffn.router.padding == "error" and n != x.shape[0]:
        raise ValueError("Real token count*K is not divisible by E")
    ids = torch.empty((e, uniform_capacity(n, e, k)), device="meta", dtype=torch.int64)
    inverse = torch.empty((x.shape[0], k), device="meta", dtype=torch.int64)
    weights = (ffn.gate_up.weight, ffn.down.weight)
    metadata = (x, *weights, ids, torch.empty_like(ids, dtype=torch.float32), inverse)
    shape, key, _, _ = _contract(metadata, _parse_spec(spec), True)
    winner = load_runtime_winner(
        key,
        MXFP8MoEConfig.from_dict,
        root=root,
        tuning_policy=policy,
        rejection=lambda c: rejection(c, shape),
    )
    return shape, key, spec, weights, winner


def _sparse(x, inputs, ffn, policy, root, lookup=None):
    from ..moe import _parse_spec, _regular_expert_spec, _selection_spec
    from .moe import _contract, rejection, resolve_config

    shape, key, spec, weights, winner = lookup or _expert_lookup(x, ffn, policy, root)
    if winner is None:
        _, z = inputs()
        operands = (z, *weights, *ffn.router(z))
        if _contract(operands, _parse_spec(spec), True)[:2] != (shape, key):
            raise ValueError("incompatible routing geometry")
        winner = resolve_config(operands, spec, True)
        if reason := rejection(winner, shape):
            raise ValueError(f"incompatible block experts {reason}")
    others = _alternatives(
        key,
        root,
        winner,
        lambda c: c.training_state == winner.training_state and not rejection(c, shape),
    )
    return [
        _FFN(
            "experts",
            experts=_regular_expert_spec(_selection_spec(c, "off", policy, root)),
        )
        for c in (winner, *others)
    ]


def _shortlists(x, modules, batch, policy, root, cost, deadline=None):
    from .self_attention import select_plan
    from .compile_ahead import _active

    attention, ffn, pre, mid = modules
    lookup = None
    compiler = _active.get()
    if compiler is not None and type(ffn) is BalancedMoE:
        from ..moe import _initial_config
        from .moe import legal_tuning_initial

        lookup = _expert_lookup(x, ffn, policy, root)
        shape, _, expert_spec, _, expert_winner = lookup
        if expert_winner is None:
            initial, _ = legal_tuning_initial(shape, _initial_config(expert_spec), "train")
            compiler.prefetch_experts(shape, initial)
    elif getattr(compiler, "speculate", False) and type(ffn) is MXFP8MLP:
        from .core import KernelContext
        from .mlp import MLP_AUTOTUNE_REVISION

        lookup = _dense_lookup(x, ffn, policy, root, "recompute")
        initial, _, legal, winner = lookup
        if winner is None and legal(initial):
            m, k = x.shape
            context = KernelContext("mxfp8_recompute_mlp", MLP_AUTOTUNE_REVISION, dict(
                m=m, k=k, h=ffn.hidden_features, o=k, precision="mxfp8",
                phase="train", activation="silu"))
            compiler.prefetch(context, initial)
    normalized = pre(x.float()).bfloat16()
    args, _ = attention._prepare(
        normalized,
        None,
        batch["sin"],
        batch["cos"],
        batch["cu_seqlens"],
        batch["max_seqlen"],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    key, mask = _plan_key(args)
    ids = []
    winner = select_plan(args, key, mask, root, policy, None, False, shortlist=ids)
    plans = [MXFP8AttentionPlan(key, i) for i in (winner, *ids)]
    cached = None

    def inputs():
        nonlocal cached
        if cached is None:
            branch = attention(normalized, plan=plans[0], **batch)
            cached = branch, mid((x + branch).float()).bfloat16()
        return cached

    if type(ffn) is BalancedMoE:
        choices = _sparse(x, inputs, ffn, policy, root, lookup)
    else:
        choices = _dense(x, inputs, ffn, mid, policy, root, cost, deadline, lookup)
    return plans, choices


def _selective_shortlists(plans, choices):
    """Only compare changes in activation storage or the fusion boundary.

    Component tuning already compared schedules for a given recipe. The
    dense choices are ordered winner-first within each storage group.
    """
    by_recipe = {}
    for choice in choices:
        by_recipe.setdefault(choice.recipe, choice)
    return plans[:1], list(by_recipe.values())


def _coordinates(n_attn, n_ffn, limit, trial):
    """Walk two axes, revisiting neighbors only when the other coordinate changed."""
    best = (0, 0)
    seen = {best}
    for _ in range(2):
        start = best
        for axis, count in ((1, n_ffn), (0, n_attn)):
            for i in range(count):
                candidate = (i, best[1]) if axis == 0 else (best[0], i)
                if candidate in seen:
                    continue
                if len(seen) > limit:
                    return best
                seen.add(candidate)
                if trial(best, candidate):
                    best = candidate
        if start == best:
            break
    return best


def _compiled(plan, modules, batch, repeats=1):
    def forward(value):
        for _ in range(repeats):
            value = plan(value, *modules, **batch)
        return value

    # Each immutable schedule needs a separate Dynamo guard set. Avoid resetting
    # the caller's graph cache or changing its process-wide recompile limit.
    forward.__code__ = forward.__code__.replace()
    return torch.compile(
        forward,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )


def _capture(plan, x, modules, batch, leaves, dy, warmup):
    compiled = _compiled(plan, modules, batch)

    def step(_):
        out = compiled(x)
        return (out, *torch.autograd.grad(out, leaves, dy))

    step(None)
    before = torch.cuda.memory_allocated()
    out = compiled(x)
    live = torch.cuda.memory_allocated() - before
    torch.autograd.grad(out, leaves, dy)
    del out
    graph, outputs = attention_plans._capture(step, None, warmup)
    return graph, outputs, live


def _consistent(timing, margin):
    # A smaller win must survive every group in two independent rounds.
    minimum = max(0.005, margin)
    ratios = timing["block_speedups"]
    return (
        len(ratios) == 4
        and all(1 < r < math.inf for r in ratios)
        and 1 / (1 - minimum) < timing["paired_speedup"] < math.inf
        and 0
        < timing["median_us"]["B"]
        < (1 - minimum) * timing["median_us"]["A"]
        < math.inf
    )


def _stack_outputs(plan, x, modules, batch, leaves, dy):
    # A preceding residual addition may change Inductor fusion at the input
    # of this block. Exercise the actual edge, without cloning model weights.
    fn = _compiled(plan, modules, batch, repeats=2)
    out = fn(x)
    return (out.detach(), *torch.autograd.grad(out, leaves, dy))


def _search(
    make,
    sizes,
    x,
    modules,
    batch,
    depth,
    cost,
    policy,
    limit,
    *,
    deadline=None,
    previous=(),
):
    x = x.detach().clone().requires_grad_()
    params = tuple(
        dict.fromkeys(p for mod in modules for p in mod.parameters() if p.requires_grad)
    )
    gen = torch.Generator(device=x.device).manual_seed(policy.seed)
    dy = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)

    def capture(pair):
        return _capture(make(pair), x, modules, batch, (x, *params), dy, policy.warmup)

    started = time.monotonic()
    base, reference, live = capture((0, 0))
    if attention_plans._errors(reference, reference, 0) is None:
        raise FloatingPointError("nonfinite transformer block reference")
    incumbent = base
    stack_reference = None
    rows = []
    charges = {(0, 0): 0}
    reused = 0
    stopped = False
    durations = []

    def trial(best, pair):
        nonlocal reused, stopped
        if stopped:
            return False
        # Only replay a matching decision against the very same incumbent.
        # Promotions still need a fresh capture, memory and gradient checks.
        prior = previous[len(rows)] if len(rows) < len(previous) else None
        if prior and (
            tuple(prior["pair"]) != pair or tuple(prior["incumbent"]) != best
        ):
            prior = None
        if prior and prior.get("reject") in ("timing", "confirmation"):
            rows.append(prior)
            reused += 1
            return False
        now = time.monotonic()
        if (
            deadline is not None
            and now + (max(durations) if durations else 0.0) >= deadline
        ):
            stopped = True
            return False
        promoted = evaluate(best, pair, prior)
        durations.append(time.monotonic() - now)
        return promoted

    def evaluate(best, pair, prior):
        nonlocal incumbent, stack_reference, reused
        graph, outputs, size = capture(pair)
        extra = max(
            0, (size - live) * depth, cost if make(pair).recipe == "mxfp8" else 0
        )
        charges[pair] = extra
        row = {
            "pair": pair,
            "incumbent": best,
            "live_bytes": size,
            "extra_saved_bytes": extra,
        }
        rows.append(row)
        if extra > policy.max_extra_saved_bytes:
            row["reject"] = "memory"
            return False
        # Every finalist must match the original on both replays, even after
        # several promotions. Never chain numerical drift through the incumbent.
        errors = []
        for _ in range(2):
            base.replay()
            graph.replay()
            errors.append(attention_plans._errors(reference, outputs, 0.01))
            with torch.no_grad():
                x.neg_()
        if None in errors:
            row["reject"] = "numerics"
            return False
        row["errors"] = errors
        if prior and "reject" not in prior:
            timing = prior["timing"]
            reused += 1
        else:
            timing = compare(
                incumbent, graph, repeats=max(4, policy.calls_per_sample), gap=0.0
            )
        row["timing"] = timing
        if (
            attention_plans._score(
                [{"weight": 1, "timing": timing}], policy.finalist_margin
            )
            is None
        ):
            if not _consistent(timing, policy.finalist_margin):
                row["reject"] = "timing"
                return False
            if prior and "reject" not in prior:
                row["confirmation"] = prior["confirmation"]
            else:
                row["confirmation"] = compare(
                    incumbent,
                    graph,
                    repeats=max(12, 2 * policy.calls_per_sample),
                    gap=0.0,
                )
            if not _consistent(row["confirmation"], policy.finalist_margin):
                row["reject"] = "confirmation"
                return False
        if depth > 1 and make(pair).recipe == "fused":
            args = (x, modules, batch, (x, *params), dy)
            if stack_reference is None:
                stack_reference = _stack_outputs(make((0, 0)), *args)
            stacked = _stack_outputs(make(pair), *args)
            errors = attention_plans._errors(stack_reference, stacked, math.inf)
            if errors is None or not all(
                math.isfinite(e) and e <= 0.01 for e in errors
            ):
                row["reject"] = "stack_numerics"
                if errors and all(map(math.isfinite, errors)):
                    row["stack_errors"] = errors
                return False
            row["stack_errors"] = errors
        incumbent = graph
        return True

    best = _coordinates(*sizes, limit, trial)
    return (
        best,
        charges[best],
        {
            "trials": rows,
            "baseline_live_bytes": live,
            "reused": reused,
            "stopped": stopped,
            "elapsed_s": time.monotonic() - started,
        },
    )


def _component_policy(policy, seconds):
    if seconds is None:
        return policy
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("max_preflight_seconds must be finite and positive")
    # Stable per-component caps keep attention cache keys deterministic.
    return replace(policy, max_seconds=min(policy.max_seconds, seconds / 3))


def _restore_progress(data):
    rows = data["trials"]
    if (
        not isinstance(rows, list)
        or len(rows) > 20
        or stable_id(rows) != data["digest"]
        or not all(
            isinstance(r, dict)
            and isinstance(r.get("pair"), list)
            and isinstance(r.get("incumbent"), list)
            and ("reject" in r or "timing" in r)
            for r in rows
        )
    ):
        raise ValueError("invalid partial transformer search")
    return rows


def _same_experts(left, right):
    # A slot is expert * capacity + rank. Ignore ordering within a token.
    capacity = left.expert_ids.shape[1]

    def choices(route):
        return (route.inverse // capacity).sort(dim=1).values

    return torch.equal(choices(left), choices(right))


def _preserve_transport(seed, chosen):
    from ._routing_guard import preserve_transport
    return preserve_transport(seed, chosen)


def _guard_routing(plan, x, modules, batch, policy, root, offsets):
    """Compare hard decisions before allowing tuned arithmetic into a block."""
    from .._routing_autotune import (
        decode_token,
        execution_config,
        parse_spec,
        selection_spec,
    )
    from ..moe import _regular_expert_spec, _selection_spec

    attention, ffn, pre, mid = modules
    router = ffn.router
    seed = plan.attention._replace(index=0)
    spec = router._selection_spec
    workload = parse_spec(spec)["workload"]

    def pinned(config):
        return selection_spec(config, "off", None, None, workload)

    baseline = pinned(router.config)
    gen = torch.Generator(device=x.device).manual_seed(policy.seed)

    def sample():
        return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)

    def check(value):
        u = pre(value.float()).bfloat16()

        def prefix(schedule):
            y = attention(u, plan=schedule, **batch)
            return mid((value + y).float()).bfloat16()

        original = prefix(seed)
        current = prefix(plan.attention) if plan.attention != seed else original
        expected = router._flat(original, baseline)
        expected = expected._replace(route_weights=expected.route_weights.detach())
        if not _same_experts(expected, router(current)):
            _, token = router._transport(current)
            if token is None:
                return router.config, original.detach(), expected
            config = (
                decode_token(token)
                if isinstance(token, tuple)
                else execution_config(token)
            )
            return config, original.detach(), expected
        return None, original.detach(), expected

    second = sample()
    # Keep only detached inputs and metadata beyond the prefix checks.
    probes = [check(value) for value in (x, second)]
    chosen = next((config for config, _, _ in probes if config is not None), None)
    if chosen is None:
        return plan

    stable = pinned(_preserve_transport(router.config, chosen))
    candidate = replace(plan, attention=seed, _ffn=replace(plan._ffn, routing=stable))
    experts = _regular_expert_spec(_selection_spec(ffn.config, "off", None, None))
    reference = replace(
        plan,
        attention=seed,
        _ffn=_FFN(
            "experts",
            experts=experts,
            routing=baseline,
            seed_shared=True,
        ),
    )
    # Different hard-selection backends can also disagree on ties. Never
    # reuse gradient qualification when this input fails the hard check.
    for _, original, expected in probes:
        if not _same_experts(expected, router._flat(original, stable)):
            return reference
    key = _route_check_key(
        reference, candidate, modules, probes[0][1], offsets, batch, policy
    )
    return _cached_route_check(
        key,
        root,
        policy,
        candidate,
        lambda: _qualify_route(
            reference, candidate, modules, batch, (x, second), sample
        ),
    )


def _route_check_key(reference, candidate, modules, z, offsets, batch, policy):
    from .._mlp_autotune import _select
    from .mlp import MLP_AUTOTUNE_REVISION
    from .moe import source_revision
    from .routing import _source_revision
    from .self_attention import _revision

    _, ffn, _, _ = modules
    shared = None
    if ffn.num_shared_experts and ffn._shared_spec is not None:
        shared = _select(
            z,
            ffn.shared_gate_up[0].weight,
            ffn.shared_down[0].weight,
            "silu",
            ffn._shared_spec,
            True,
            backward_state=ffn.shared_backward_state,
        )
    variant = stable_id(
        (
            _revision(),
            source_revision(),
            _source_revision(),
            MLP_AUTOTUNE_REVISION,
            torch.__version__,
            torch.version.cuda,
            torch.get_float32_matmul_precision(),
            repr(reference),
            repr(candidate),
            offsets,
            batch["max_seqlen"],
            policy.seed,
            ffn.router.affinity_layout,
            ffn.router.affinity_precision,
            ffn.shared_config.to_dict(),
            ffn.shared_backward_state,
            shared,
            [
                (tuple(p.shape), tuple(p.stride()), str(p.dtype))
                for m in modules
                for p in m.parameters()
            ],
        )
    )
    return runtime_winner_key(
        "transformer_route_check",
        MXFP8Problem(*z.shape, ffn.expert_hidden_features),
        device=z.device,
        kernel_revision=1,
        variant=variant,
    )


def _cached_route_check(key, root, policy, candidate, validate):
    # This record qualifies a schedule pair, never a set of token assignments.
    def restore(data):
        if data.get("qualified") is not True or data.get("variant") != key.variant:
            raise ValueError("invalid block routing qualification")
        return candidate

    with runtime_tuning_lock(key, root=root):
        if policy.cache_behavior == "reuse":
            cached = load_runtime_winner(key, restore, root=root)
            if cached is not None:
                return cached
        result = validate()
        if result is candidate:
            save_runtime_winner(
                key,
                {"qualified": True, "variant": key.variant},
                config_id=key.variant,
                root=root,
                metadata={"batches": 2, "per_tensor_relative_l2": 0.01},
            )
        elif policy.cache_behavior == "refine":
            # A failed recheck supersedes the old success for this pair.
            (root / key.relative_path).unlink(missing_ok=True)
        return result


def _qualify_route(reference, candidate, modules, batch, samples, gradient):
    """A changed hard assignment requires a compiled, per-tensor comparison."""
    params = tuple(dict.fromkeys(p for mod in modules for p in mod.parameters()))
    arms = [_compiled(p, modules, batch) for p in (reference, candidate)]
    for sample in samples:
        value = sample.detach().clone().requires_grad_()
        dy = gradient()

        def evaluate(fn, value=value, dy=dy):
            out = fn(value)
            return (out.detach(), *torch.autograd.grad(out, (value, *params), dy))

        expected = evaluate(arms[0])
        if attention_plans._errors(expected, expected, 0) is None:
            raise FloatingPointError("nonfinite untuned block reference")
        if attention_plans._errors(expected, evaluate(arms[1]), 0.01) is None:
            return reference
    return candidate


def tune_transformer_block(
    x,
    attention,
    ffn,
    pre_norm,
    mid_norm,
    *,
    depth,
    tuning_policy,
    cu_seqlens,
    max_seqlen,
    sin=None,
    cos=None,
    autotune_cache_dir=None,
    max_block_trials=12,
    max_preflight_seconds=None,
    refinement="selective",
) -> TransformerBlockPlan:
    """Refine a repeated pre-norm training block outside compilation or CUDA capture.

    Use the returned callable with the same modules or compatible layers, BF16
    input and packed self-attention keywords. Compile with emulate_precision_casts
    enabled and triton.cudagraphs disabled before outer CUDA graph capture.
    The budget is extra live forward storage across depth relative to independent
    tuning, not a limit on temporary workspaces or total device memory.
    max_preflight_seconds sets a soft wall budget across the preflight. Required
    component initialization and admitted trials always finish their checks.
    By default, compare only the winners of distinct dense
    storage and fusion recipes. A single recipe needs no whole-block search.
    Set refinement="full" to compare additional component schedules.
    MoE preflight probes hard assignments in both modes. A disagreement
    triggers qualification of a forward-preserving schedule against the seed.
    Warm up the returned plan before capture, including any shared expert.
    """
    if refinement not in ("full", "selective"):
        raise ValueError("refinement must be 'full' or 'selective'")
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    if type(max_block_trials) is not int or not 1 <= max_block_trials <= 20:
        raise ValueError("max_block_trials must be between 1 and 20")
    if not isinstance(tuning_policy, AutotunePolicy):
        raise TypeError("expected AutotunePolicy")
    policy = _component_policy(tuning_policy.for_pass(True), max_preflight_seconds)
    deadline = (
        None
        if max_preflight_seconds is None
        else time.monotonic() + max_preflight_seconds
    )
    if (
        torch.compiler.is_compiling()
        or not x.is_cuda
        or type(attention) is not MXFP8Attention
    ):
        raise ValueError("run MXFP8Attention preflight on CUDA before compilation")
    layout = _layout(x, ffn, pre_norm, mid_norm)
    modules = (attention, ffn, pre_norm, mid_norm)
    if any(t is not None and t.requires_grad for t in (sin, cos)):
        raise ValueError("block tuning requires constant RoPE tables")
    if any(
        p.device != x.device or not p.requires_grad
        for m in modules
        for p in m.parameters()
    ):
        raise ValueError("expected trainable block weights on the input device")
    batch = {"cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen, "sin": sin, "cos": cos}
    root = (
        default_cache_dir()
        if autotune_cache_dir is None
        else Path(autotune_cache_dir).expanduser()
    )
    if policy.max_seconds < tuning_policy.max_seconds:
        # A short component search must never replace an ordinary full-budget winner.
        root = root / "block_budgets" / stable_id(policy.max_seconds)
    cost = _saved_cost(x.size(0), layout[1][0], depth)
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("tune the block before CUDA capture")
        if (
            cu_seqlens.device != x.device
            or cu_seqlens.dtype != torch.int32
            or cu_seqlens.ndim != 1
            or type(max_seqlen) is not int
            or max_seqlen <= 0
        ):
            raise ValueError("expected packed int32 offsets and a positive max_seqlen")
        offsets = cu_seqlens.tolist()
        if (
            len(offsets) < 2
            or offsets[0] != 0
            or offsets[-1] != x.size(0)
            or any(b < a or b - a > max_seqlen for a, b in itertools.pairwise(offsets))
        ):
            raise ValueError("invalid packed offsets")
        with torch.random.fork_rng(devices=[x.device]):
            plans, choices = _shortlists(
                x, modules, batch, policy, root, cost, deadline
            )

            def finish(plan):
                if type(ffn) is not BalancedMoE:
                    return plan
                return _guard_routing(plan, x, modules, batch, policy, root, offsets)

            if refinement == "selective":
                plans, choices = _selective_shortlists(plans, choices)
                if len(choices) == 1:
                    return finish(
                        TransformerBlockPlan(plans[0], choices[0], layout, depth)
                    )
            sizes = (len(plans), len(choices))

            def make(pair, extra=0):
                return TransformerBlockPlan(
                    plans[pair[0]], choices[pair[1]], layout, depth, extra
                )

            from .mlp import MLP_AUTOTUNE_REVISION
            from .moe import source_revision
            from .self_attention import _revision

            revisions = (
                _revision(),
                MLP_AUTOTUNE_REVISION,
                source_revision() if type(ffn) is BalancedMoE else None,
            )
            context = (
                revisions,
                torch.__version__,
                torch.version.cuda,
                layout,
                depth,
                offsets,
                max_seqlen,
            )
            selection = (
                asdict(policy),
                repr(plans),
                repr(choices),
                [
                    (tuple(p.shape), str(p.dtype), p.requires_grad)
                    for m in modules
                    for p in m.parameters()
                ],
                getattr(ffn, "_shared_spec", None),
                getattr(getattr(ffn, "router", None), "_selection_spec", None),
                getattr(ffn, "shared_backward_state", None),
            )
            variant = stable_id((*context, max_block_trials, *selection))
            key = runtime_winner_key(
                "transformer_block",
                MXFP8Problem(*x.shape, layout[1][0]),
                device=x.device,
                kernel_revision=3
                if any(c.recipe == "fused" for c in choices) and depth > 1
                else 2,
                variant=variant,
            )

            def restore(data):
                a, b, extra = data["attention"], data["ffn"], data["extra_saved_bytes"]
                if (
                    not all(
                        type(i) is int and 0 <= i < n for i, n in zip((a, b), sizes)
                    )
                    or type(extra) is not int
                    or not 0 <= extra <= policy.max_extra_saved_bytes
                    or (choices[b].recipe == "mxfp8" and extra < cost)
                ):
                    raise ValueError("invalid transformer block winner")
                return make((a, b), extra)

            # Share the lock and partial journal across trial limits. Completed
            # winners retain the original, limit-specific on-disk identity.
            journal = replace(
                key, variant=stable_id(("progress-v1", *context, *selection))
            )
            progress_root = root / "block_progress"
            with runtime_tuning_lock(journal, root=root):
                previous = ()
                if policy.cache_behavior == "reuse":
                    cached = load_runtime_winner(key, restore, root=root)
                    if cached is not None:
                        return finish(cached)
                    previous = (
                        load_runtime_winner(
                            journal, _restore_progress, root=progress_root
                        )
                        or ()
                    )
                if deadline is not None and time.monotonic() >= deadline:
                    return finish(make((0, 0)))
                stream = torch.cuda.Stream()
                current = torch.cuda.current_stream()
                stream.wait_stream(current)
                try:
                    with torch.cuda.stream(stream):
                        pair, extra, evidence = _search(
                            make,
                            sizes,
                            x,
                            modules,
                            batch,
                            depth,
                            cost,
                            policy,
                            max_block_trials,
                            deadline=deadline,
                            previous=previous,
                        )
                finally:
                    current.wait_stream(stream)
                rows = evidence["trials"]
                if len(rows) > len(previous) and any("timing" in row for row in rows):
                    digest = stable_id(rows)
                    save_runtime_winner(
                        journal,
                        {"trials": rows, "digest": digest},
                        config_id=digest,
                        root=progress_root,
                    )
                if not evidence["stopped"] and any("timing" in row for row in rows):
                    data = {
                        "attention": pair[0],
                        "ffn": pair[1],
                        "extra_saved_bytes": extra,
                    }
                    save_runtime_winner(
                        key,
                        data,
                        config_id=stable_id(data),
                        root=root,
                        metadata=dict(
                            **evidence,
                            depth=depth,
                            budget=policy.max_extra_saved_bytes,
                            recipes=[c.recipe for c in choices],
                            attention=[a.index for a in plans],
                        ),
                    )
                return finish(make(pair, extra))
